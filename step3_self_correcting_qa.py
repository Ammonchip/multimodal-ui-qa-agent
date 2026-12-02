import asyncio
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from openai import AsyncOpenAI

from step1_ui_renderer import (
    ARTIFACTS_DIR,
    RenderedSnapshot,
    render_html_artifact,
    write_default_fixtures,
)
from step2_vlm_critic import (
    VisualAuditReport,
    _create_vlm_client,
    annotate_defects_on_image,
    audit_snapshot_with_vlm,
)

SELF_HEAL_DIR = ARTIFACTS_DIR / "self_heal"


class QALoopState(TypedDict):
    fixture_name: str
    current_html: str
    iteration: int
    max_iterations: int
    latest_snapshot: dict[str, Any] | None
    latest_report: dict[str, Any] | None
    score_history: list[int]
    final_status: Literal["running", "passed", "max_iterations_reached"]


PATCH_SYSTEM_PROMPT = """Você é um Engenheiro Frontend Sênior especialista em CSS Grid/Flexbox, layout responsivo e acessibilidade WCAG.
Você receberá:
1. O código-fonte completo de um arquivo HTML/CSS com defeitos visuais.
2. O relatório JSON estruturado produzido por um auditor VLM com os defeitos detectados, severidades e dicas de correção.

Sua tarefa:
- Corrija TODOS os defeitos apontados no relatório visual (overflow horizontal de tabelas, desalinhamento de cards em grid, sobreposição de botões com posicionamento absoluto e baixo contraste de texto).
- Preserve integralmente todos os IDs (`#deploy-btn`, `#kpi-cpu`, `#kpi-cpu-val`, `#kpi-mem`, `#kpi-err`, `#nodes-table-box`), textos, dados e estrutura semântica da página.
- Retorne EXCLUSIVAMENTE o documento HTML completo corrigido (`<!DOCTYPE html>...</html>`), sem blocos Markdown e sem explicações antes ou depois.
"""


def _extract_html_document(raw_text: str) -> str:
    """Remove blocos <think> e cercas Markdown para extrair o HTML puro."""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw_text, flags=re.IGNORECASE).strip()
    fence_match = re.search(r"```(?:html)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    doc_start = cleaned.lower().find("<!doctype html")
    if doc_start == -1:
        doc_start = cleaned.lower().find("<html")
    doc_end = cleaned.lower().rfind("</html>")
    if doc_start != -1 and doc_end != -1:
        return cleaned[doc_start : doc_end + len("</html>")]
    return cleaned


def _create_coder_client() -> tuple[AsyncOpenAI, str]:
    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key or api_key == "nvapi-sua-chave-aqui":
        raise RuntimeError("Defina NVIDIA_API_KEY válida no arquivo .env antes de executar.")

    base_url = os.getenv("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1")
    model = os.getenv(
        "LLM_MODEL",
        os.getenv("VLM_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b"),
    )
    return AsyncOpenAI(api_key=api_key, base_url=base_url), model


def build_self_correcting_qa_graph():
    """Constrói o grafo cíclico render -> vlm_audit -> patch_code -> render."""

    async def render_node(state: QALoopState) -> dict[str, Any]:
        SELF_HEAL_DIR.mkdir(parents=True, exist_ok=True)
        idx = state["iteration"]

        iter_html_path = SELF_HEAL_DIR / f"iter_{idx}.html"
        iter_html_path.write_text(state["current_html"], encoding="utf-8")

        snapshot = await render_html_artifact(
            iter_html_path,
            fixture_name="broken_dashboard",
        )
        iter_png_path = SELF_HEAL_DIR / f"iter_{idx}.png"
        shutil.copy2(snapshot.screenshot_path, iter_png_path)
        snapshot.screenshot_path = str(iter_png_path)

        print(
            f"[ITER {idx}] Render concluído -> {iter_png_path.name} | "
            f"Overflows DOM: {len(snapshot.dom_telemetry.overflow_containers)} | "
            f"Card tops: {snapshot.dom_telemetry.card_top_positions}"
        )
        return {"latest_snapshot": snapshot.model_dump()}

    async def audit_node(state: QALoopState) -> dict[str, Any]:
        idx = state["iteration"]
        snapshot = RenderedSnapshot.model_validate(state["latest_snapshot"])
        report = await audit_snapshot_with_vlm(snapshot)

        annotated_path = SELF_HEAL_DIR / f"iter_{idx}_annotated.png"
        report_path = SELF_HEAL_DIR / f"iter_{idx}_audit.json"

        annotate_defects_on_image(Path(snapshot.screenshot_path), report, annotated_path)
        report_path.write_text(
            json.dumps(report.model_dump(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        new_scores = [*state["score_history"], report.visual_quality_score]
        status: Literal["running", "passed", "max_iterations_reached"] = "running"
        if report.passed:
            status = "passed"
        elif idx >= state["max_iterations"]:
            status = "max_iterations_reached"

        print(
            f"[ITER {idx}] Auditoria VLM -> passed={report.passed} | "
            f"score={report.visual_quality_score}/100 | defeitos={len(report.defects)}"
        )
        for d in report.defects:
            print(f"           - {d.defect_id} [{d.severity}] {d.category}: {d.description}")

        return {
            "latest_report": report.model_dump(),
            "score_history": new_scores,
            "final_status": status,
        }

    def route_after_audit(state: QALoopState) -> Literal["patch_code", "__end__"]:
        if state["final_status"] in {"passed", "max_iterations_reached"}:
            return END
        return "patch_code"

    async def patch_node(state: QALoopState) -> dict[str, Any]:
        idx = state["iteration"]
        report = VisualAuditReport.model_validate(state["latest_report"])
        client, model = _create_coder_client()

        user_prompt = (
            f"Iteração atual: {idx}.\n"
            f"Relatório de defeitos visuais detectados:\n"
            f"{json.dumps(report.model_dump(), indent=2, ensure_ascii=False)}\n\n"
            f"Código HTML/CSS atual para corrigir:\n"
            f"{state['current_html']}"
        )

        completion = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": PATCH_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=8192,
        )

        raw_html = completion.choices[0].message.content or ""
        patched_html = _extract_html_document(raw_html)
        if "<html" not in patched_html.lower():
            raise RuntimeError("O modelo não retornou um documento HTML válido no patch_node.")

        print(f"[ITER {idx}] Patch HTML/CSS gerado ({len(patched_html)} chars). Avançando para iteração {idx + 1}...")
        return {
            "current_html": patched_html,
            "iteration": idx + 1,
        }

    graph = StateGraph(QALoopState)
    graph.add_node("render", render_node)
    graph.add_node("audit", audit_node)
    graph.add_node("patch_code", patch_node)

    graph.add_edge(START, "render")
    graph.add_edge("render", "audit")
    graph.add_conditional_edges(
        "audit",
        route_after_audit,
        {
            "patch_code": "patch_code",
            END: END,
        },
    )
    graph.add_edge("patch_code", "render")

    return graph.compile()


async def run_self_healing_demo(max_iterations: int = 3) -> QALoopState:
    if SELF_HEAL_DIR.exists():
        shutil.rmtree(SELF_HEAL_DIR)
    SELF_HEAL_DIR.mkdir(parents=True, exist_ok=True)

    fixtures = write_default_fixtures()
    broken_html = fixtures["broken_dashboard"].read_text(encoding="utf-8")

    _, vlm_model = _create_vlm_client()
    _, coder_model = _create_coder_client()
    print(f"VLM Auditor: {vlm_model} | Code Patcher: {coder_model}")
    print(f"Iniciando loop de autocorreção (max_iterations={max_iterations})...\n" + "-" * 76)

    app = build_self_correcting_qa_graph()
    initial_state: QALoopState = {
        "fixture_name": "broken_dashboard",
        "current_html": broken_html,
        "iteration": 0,
        "max_iterations": max_iterations,
        "latest_snapshot": None,
        "latest_report": None,
        "score_history": [],
        "final_status": "running",
    }

    final_state = await app.ainvoke(initial_state)

    final_html_path = SELF_HEAL_DIR / "final_fixed.html"
    final_html_path.write_text(final_state["current_html"], encoding="utf-8")

    print("-" * 76)
    print(f"Status Final: {final_state['final_status']}")
    print(f"Histórico de Scores: {final_state['score_history']}")
    print(f"HTML Corrigido Salvo em: {final_html_path}")
    return final_state


if __name__ == "__main__":
    asyncio.run(run_self_healing_demo(max_iterations=3))
