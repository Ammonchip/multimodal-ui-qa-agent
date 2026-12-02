import argparse
import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

from PIL import Image
from pydantic import BaseModel

import step3_self_correcting_qa as step3
from step1_ui_renderer import (
    DomGeometryTelemetry,
    RenderedSnapshot,
    render_html_artifact,
    write_default_fixtures,
)
from step2_vlm_critic import (
    VisualAuditReport,
    VisualDefect,
    _extract_clean_json,
    annotate_defects_on_image,
    audit_snapshot_with_vlm,
)


class CaseEvaluationResult(BaseModel):
    case_id: str
    mode: Literal["offline_deterministic", "live_vlm"]
    passed: bool
    latency_ms: float
    metrics: dict[str, Any]
    details: str


# ---------------------------------------------------------------------------
# 1. Avaliacoes Deterministicas Offline (DOM Ground Truth + Parser + Grafo)
# ---------------------------------------------------------------------------


async def eval_dom_ground_truth_telemetry() -> CaseEvaluationResult:
    t0 = time.perf_counter()
    fixtures = write_default_fixtures()

    broken_snap = await render_html_artifact(
        fixtures["broken_dashboard"],
        fixture_name="broken_dashboard",
    )
    clean_snap = await render_html_artifact(
        fixtures["clean_dashboard"],
        fixture_name="clean_dashboard",
    )

    broken_overflows = len(broken_snap.dom_telemetry.overflow_containers)
    broken_tops = broken_snap.dom_telemetry.card_top_positions
    drift_px = abs(broken_tops["kpi-mem"] - broken_tops["kpi-cpu"])

    clean_overflows = len(clean_snap.dom_telemetry.overflow_containers)
    clean_tops = clean_snap.dom_telemetry.card_top_positions
    clean_aligned = len(set(clean_tops.values())) == 1

    assert broken_overflows >= 1, "broken_dashboard deveria acusar overflow horizontal no DOM."
    assert drift_px >= 30, f"broken_dashboard deveria acusar drift vertical (obtido={drift_px}px)."
    assert clean_overflows == 0, "clean_dashboard nao deveria ter overflow horizontal."
    assert clean_aligned, f"clean_dashboard deveria ter cards alinhados (obtido={clean_tops})."

    elapsed = round((time.perf_counter() - t0) * 1000, 2)
    return CaseEvaluationResult(
        case_id="dom_geometric_ground_truth",
        mode="offline_deterministic",
        passed=True,
        latency_ms=elapsed,
        metrics={
            "broken_overflows": broken_overflows,
            "broken_card_drift_px": drift_px,
            "clean_overflows": clean_overflows,
            "clean_aligned": clean_aligned,
        },
        details="Playwright extraiu ground truth geometrico deterministico para broken e clean.",
    )


def eval_vlm_parser_and_pillow_annotator() -> CaseEvaluationResult:
    t0 = time.perf_counter()

    simulated_raw_response = """<think>
Analisando a captura de tela: a tabela #nodes-table-box possui corte horizontal
e o card #kpi-mem esta deslocado 42px para baixo em relacao aos vizinhos.
</think>
```json
{
  "fixture_name": "broken_dashboard",
  "passed": false,
  "visual_quality_score": 58,
  "summary": "Overflow horizontal na tabela e desalinhamento vertical no grid.",
  "defects": [
    {
      "defect_id": "DEF-01",
      "category": "layout_overflow",
      "severity": "major",
      "element_selector_or_label": "#nodes-table-box",
      "description": "Tabela cortada horizontalmente.",
      "css_fix_hint": "Definir width: 100% na tabela e wrapper.",
      "bbox_norm": [25, 430, 380, 590]
    }
  ]
}
```"""

    cleaned = _extract_clean_json(simulated_raw_response)
    report = VisualAuditReport.model_validate_json(cleaned)
    assert not report.passed
    assert report.visual_quality_score == 58
    assert len(report.defects) == 1

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        raw_png = tmp / "blank.png"
        ann_png = tmp / "annotated.png"

        Image.new("RGB", (1280, 800), color=(15, 23, 42)).save(raw_png, format="PNG")
        annotate_defects_on_image(raw_png, report, ann_png)

        assert ann_png.exists(), "Arquivo anotado nao foi gerado."
        assert raw_png.read_bytes() != ann_png.read_bytes(), (
            "Imagem anotada identica a original; bounding box nao foi desenhado."
        )

    elapsed = round((time.perf_counter() - t0) * 1000, 2)
    return CaseEvaluationResult(
        case_id="vlm_parser_and_bbox_annotator",
        mode="offline_deterministic",
        passed=True,
        latency_ms=elapsed,
        metrics={"parsed_defects": len(report.defects), "score": report.visual_quality_score},
        details="Sanitizacao de <think>/Markdown, validacao Pydantic e desenho Pillow validados.",
    )


async def eval_langgraph_loop_convergence_offline() -> CaseEvaluationResult:
    t0 = time.perf_counter()

    orig_render = step3.render_html_artifact
    orig_audit = step3.audit_snapshot_with_vlm
    orig_coder = step3._create_coder_client
    orig_dir = step3.SELF_HEAL_DIR

    render_calls = {"count": 0}

    async def fake_render(
        html_path: Path,
        fixture_name: Literal["broken_dashboard", "clean_dashboard"],
        viewport_width: int = 1280,
        viewport_height: int = 800,
    ) -> RenderedSnapshot:
        idx = render_calls["count"]
        render_calls["count"] += 1
        png_path = html_path.parent / f"stub_render_{idx}.png"
        Image.new("RGB", (1280, 800), color=(15, 23, 42)).save(png_path, format="PNG")
        return RenderedSnapshot(
            fixture_name=fixture_name,
            html_path=str(html_path),
            screenshot_path=str(png_path),
            image_width=1280,
            image_height=800,
            base64_bytes=1024,
            dom_telemetry=DomGeometryTelemetry(
                viewport_width=1280,
                viewport_height=800,
                overflow_containers=[] if idx > 0 else [{"id": "nodes-table-box", "clientWidth": 458, "scrollWidth": 792}],
                button_kpi_overlaps=[],
                card_top_positions={"kpi-cpu": 171.0, "kpi-mem": 171.0 if idx > 0 else 213.0, "kpi-err": 171.0},
            ),
        )

    async def fake_audit(snapshot: RenderedSnapshot) -> VisualAuditReport:
        if snapshot.dom_telemetry.overflow_containers:
            return VisualAuditReport(
                fixture_name=snapshot.fixture_name,
                passed=False,
                visual_quality_score=52,
                summary="Defeitos detectados na iteracao 0.",
                defects=[
                    VisualDefect(
                        defect_id="DEF-01",
                        category="layout_overflow",
                        severity="major",
                        element_selector_or_label="#nodes-table-box",
                        description="Overflow horizontal.",
                        css_fix_hint="width: 100%",
                        bbox_norm=[20, 430, 380, 590],
                    )
                ],
            )
        return VisualAuditReport(
            fixture_name=snapshot.fixture_name,
            passed=True,
            visual_quality_score=96,
            summary="Layout corrigido e aprovado.",
            defects=[],
        )

    class FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            html = "<!DOCTYPE html><html><body><div>Fixed</div></body></html>"
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=html))]
            )

    def fake_coder_client() -> tuple[Any, str]:
        return SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions())), "stub-coder"

    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            step3.SELF_HEAL_DIR = Path(tmpdir)
            step3.render_html_artifact = fake_render
            step3.audit_snapshot_with_vlm = fake_audit
            step3._create_coder_client = fake_coder_client

            app = step3.build_self_correcting_qa_graph()
            final_state: step3.QALoopState = await app.ainvoke(
                {
                    "fixture_name": "broken_dashboard",
                    "current_html": "<!DOCTYPE html><html><body><div>Broken</div></body></html>",
                    "iteration": 0,
                    "max_iterations": 3,
                    "latest_snapshot": None,
                    "latest_report": None,
                    "score_history": [],
                    "final_status": "running",
                }
            )
        finally:
            step3.SELF_HEAL_DIR = orig_dir
            step3.render_html_artifact = orig_render
            step3.audit_snapshot_with_vlm = orig_audit
            step3._create_coder_client = orig_coder

    assert final_state["final_status"] == "passed"
    assert final_state["score_history"] == [52, 96]

    elapsed = round((time.perf_counter() - t0) * 1000, 2)
    return CaseEvaluationResult(
        case_id="langgraph_self_heal_convergence",
        mode="offline_deterministic",
        passed=True,
        latency_ms=elapsed,
        metrics={"score_history": final_state["score_history"], "iterations_used": final_state["iteration"]},
        details="Grafo ciclico convergiu de score 52 para 96 em 1 ciclo de patch.",
    )


# ---------------------------------------------------------------------------
# 2. Avaliacoes Live com VLM NVIDIA NIM
# ---------------------------------------------------------------------------


async def run_live_vlm_evaluations() -> list[CaseEvaluationResult]:
    results: list[CaseEvaluationResult] = []
    fixtures = write_default_fixtures()

    # Caso Live 1: Comparacao do Auditor VLM contra Ground Truth do DOM
    t0 = time.perf_counter()
    broken_snap = await render_html_artifact(fixtures["broken_dashboard"], fixture_name="broken_dashboard")
    clean_snap = await render_html_artifact(fixtures["clean_dashboard"], fixture_name="clean_dashboard")

    broken_report = await audit_snapshot_with_vlm(broken_snap)
    clean_report = await audit_snapshot_with_vlm(clean_snap)

    detected_categories = {d.category for d in broken_report.defects}
    expected_dom_categories = {"layout_overflow", "alignment_drift"}
    matched_ground_truth = bool(detected_categories & expected_dom_categories)

    passed_1 = (
        not broken_report.passed
        and broken_report.visual_quality_score < 90
        and matched_ground_truth
        and clean_report.passed
        and clean_report.visual_quality_score >= 90
    )
    results.append(
        CaseEvaluationResult(
            case_id="live_vlm_vs_dom_ground_truth",
            mode="live_vlm",
            passed=passed_1,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            metrics={
                "broken_score": broken_report.visual_quality_score,
                "broken_categories": sorted(detected_categories),
                "clean_score": clean_report.visual_quality_score,
            },
            details="VLM distinguiu broken vs clean e alinhou categorias com o ground truth do DOM.",
        )
    )

    # Caso Live 2: Convergencia end-to-end do loop de autocorrecao
    t1 = time.perf_counter()
    final_state = await step3.run_self_healing_demo(max_iterations=3)
    scores = final_state["score_history"]
    passed_2 = (
        final_state["final_status"] == "passed"
        and len(scores) >= 2
        and scores[-1] >= 90
        and scores[-1] > scores[0]
    )
    results.append(
        CaseEvaluationResult(
            case_id="live_self_healing_end_to_end",
            mode="live_vlm",
            passed=passed_2,
            latency_ms=round((time.perf_counter() - t1) * 1000, 2),
            metrics={
                "final_status": final_state["final_status"],
                "score_history": scores,
            },
            details=f"Autocorrecao VLM+Coder convergiu: {scores[0]} -> {scores[-1]}.",
        )
    )

    return results


# ---------------------------------------------------------------------------
# Entrypoints pytest (sincronos, retornam None) e CLI
# ---------------------------------------------------------------------------


def test_dom_geometric_ground_truth() -> None:
    assert asyncio.run(eval_dom_ground_truth_telemetry()).passed


def test_vlm_parser_and_bbox_annotator() -> None:
    assert eval_vlm_parser_and_pillow_annotator().passed


def test_langgraph_self_heal_convergence() -> None:
    assert asyncio.run(eval_langgraph_loop_convergence_offline()).passed


async def async_main(include_live: bool, output_json: str | None) -> None:
    report: list[CaseEvaluationResult] = [
        await eval_dom_ground_truth_telemetry(),
        eval_vlm_parser_and_pillow_annotator(),
        await eval_langgraph_loop_convergence_offline(),
    ]

    if include_live:
        report.extend(await run_live_vlm_evaluations())

    print("\n=== RELATÓRIO DE AVALIAÇÃO — MULTIMODAL UI QA AGENT ===")
    print(f"{'CASE ID':<34} | {'MODE':<21} | {'PASS':<6} | {'LATENCY (ms)':<12} | METRICS")
    print("-" * 112)
    for item in report:
        status = "PASS" if item.passed else "FAIL"
        metrics_str = json.dumps(item.metrics, ensure_ascii=False)
        print(
            f"{item.case_id:<34} | {item.mode:<21} | {status:<6} | "
            f"{item.latency_ms:<12.2f} | {metrics_str}"
        )

    if output_json:
        Path(output_json).write_text(
            json.dumps([r.model_dump() for r in report], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"\nRelatório JSON salvo em: {output_json}")

    if not all(r.passed for r in report):
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Harness de avaliacao QA Visual Multimodal.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Inclui avaliacao end-to-end contra o VLM NVIDIA NIM configurado no .env.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Caminho opcional para exportar o relatorio JSON (ex: eval_report.json).",
    )
    args = parser.parse_args()
    asyncio.run(async_main(include_live=args.live, output_json=args.output))
