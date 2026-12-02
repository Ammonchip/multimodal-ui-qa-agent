import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any, Literal

from openai import AsyncOpenAI, BadRequestError
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field

from step1_ui_renderer import (
    ARTIFACTS_DIR,
    RenderedSnapshot,
    encode_png_to_base64,
    render_html_artifact,
    write_default_fixtures,
)

DefectCategory = Literal[
    "contrast_violation",
    "element_overlap",
    "alignment_drift",
    "layout_overflow",
    "other",
]
DefectSeverity = Literal["critical", "major", "minor"]


class VisualDefect(BaseModel):
    defect_id: str = Field(description="Identificador sequencial, ex: DEF-01")
    category: DefectCategory
    severity: DefectSeverity
    element_selector_or_label: str = Field(
        description="Seletor CSS, ID ou texto visivel do componente afetado."
    )
    description: str = Field(description="Descricao objetiva do problema visual detectado.")
    css_fix_hint: str = Field(
        description="Sugestao concreta de correcao em CSS/HTML para resolver o defeito."
    )
    bbox_norm: list[int] = Field(
        min_length=4,
        max_length=4,
        description="Coordenadas normalizadas [x_min, y_min, x_max, y_max] na escala 0 a 1000.",
    )


class VisualAuditReport(BaseModel):
    fixture_name: str
    passed: bool = Field(
        description="True apenas se score >= 90 e nao houver defeitos critical ou major."
    )
    visual_quality_score: int = Field(ge=0, le=100)
    summary: str
    defects: list[VisualDefect] = Field(default_factory=list)


SYSTEM_PROMPT = """Você é um Engenheiro Principal de QA Visual e Acessibilidade de Interfaces Web.
Analise a captura de tela da interface fornecida junto com a telemetria geométrica do DOM.

Categorias de defeitos a inspecionar:
1. "contrast_violation": texto de baixo contraste difícil de ler em relação ao fundo.
2. "element_overlap": botões ou elementos sobrepondo outros componentes ou fora do fluxo esperado.
3. "alignment_drift": cards ou colunas de um mesmo grid desalinhados verticalmente.
4. "layout_overflow": tabelas ou contêineres cortados horizontalmente por overflow oculto.

Regras estritas de saída:
- Seja conciso no raciocínio interno e responda EXCLUSIVAMENTE com um único objeto JSON válido, sem texto extra.
- Use coordenadas normalizadas `bbox_norm` como `[x_min, y_min, x_max, y_max]` com 4 inteiros entre 0 e 1000.
- Se a interface estiver alinhada, legível e sem cortes, retorne `"passed": true`, `"visual_quality_score"` >= 92 e `"defects": []`.

Formato JSON exato esperado:
{
  "fixture_name": "nome_da_fixture",
  "passed": false,
  "visual_quality_score": 45,
  "summary": "Resumo técnico objetivo da auditoria.",
  "defects": [
    {
      "defect_id": "DEF-01",
      "category": "contrast_violation",
      "severity": "major",
      "element_selector_or_label": ".subtitle",
      "description": "Texto cinza escuro sobre fundo cinza médio com baixo contraste.",
      "css_fix_hint": "Alterar color para #f8fafc e background para #334155.",
      "bbox_norm": [40, 85, 360, 120]
    }
  ]
}
"""


def _create_vlm_client() -> tuple[AsyncOpenAI, str]:
    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key or api_key == "nvapi-sua-chave-aqui":
        raise RuntimeError("Defina NVIDIA_API_KEY válida no arquivo .env antes de executar.")

    base_url = os.getenv("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1")
    model = os.getenv(
        "VLM_MODEL",
        os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b"),
    )
    return AsyncOpenAI(api_key=api_key, base_url=base_url), model


def _extract_clean_json(raw_text: str) -> str:
    """Remove blocos <think> e cercas Markdown antes de validar no Pydantic."""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw_text, flags=re.IGNORECASE).strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def _extract_model_payload(completion: Any) -> str:
    """Extrai message.content com fallback para reasoning_content e erro diagnostico."""
    choice = completion.choices[0]
    message = choice.message
    content = getattr(message, "content", None)

    if isinstance(content, str) and content.strip():
        return content

    # Alguns endpoints NIM expoem reasoning_content em model_extra quando content trunca
    reasoning = getattr(message, "reasoning_content", None)
    if not reasoning and getattr(message, "model_extra", None):
        reasoning = message.model_extra.get("reasoning_content")

    if isinstance(reasoning, str) and "{" in reasoning and "}" in reasoning:
        return reasoning

    raise RuntimeError(
        f"VLM retornou content vazio (finish_reason={choice.finish_reason}). "
        f"Aumente max_tokens ou verifique o modelo configurado."
    )


def annotate_defects_on_image(
    screenshot_path: Path,
    report: VisualAuditReport,
    output_path: Path,
) -> Path:
    """Desenha bounding boxes coloridos por severidade sobre o screenshot original."""
    severity_colors: dict[str, tuple[int, int, int]] = {
        "critical": (239, 68, 68),   # Vermelho
        "major": (245, 158, 11),     # Ambar
        "minor": (56, 189, 248),     # Ciano
    }

    with Image.open(screenshot_path).convert("RGB") as img:
        width, height = img.size
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.load_default(size=14)
        except TypeError:
            font = ImageFont.load_default()

        for defect in report.defects:
            nx1, ny1, nx2, ny2 = defect.bbox_norm
            x1 = max(0, min(width - 2, int((nx1 / 1000.0) * width)))
            y1 = max(0, min(height - 2, int((ny1 / 1000.0) * height)))
            x2 = max(x1 + 2, min(width - 1, int((nx2 / 1000.0) * width)))
            y2 = max(y1 + 2, min(height - 1, int((ny2 / 1000.0) * height)))

            color = severity_colors.get(defect.severity, (239, 68, 68))
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

            label = f"{defect.defect_id} [{defect.severity.upper()}] {defect.category}"
            text_bbox = draw.textbbox((0, 0), label, font=font)
            tw = text_bbox[2] - text_bbox[0]
            th = text_bbox[3] - text_bbox[1]

            badge_y1 = y1 - th - 8 if y1 >= th + 10 else y1 + 2
            badge_y2 = badge_y1 + th + 6
            badge_x2 = min(width - 1, x1 + tw + 10)

            draw.rectangle([x1, badge_y1, badge_x2, badge_y2], fill=color)
            draw.text((x1 + 5, badge_y1 + 3), label, fill=(255, 255, 255), font=font)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(output_path, format="PNG")

    return output_path


async def audit_snapshot_with_vlm(snapshot: RenderedSnapshot) -> VisualAuditReport:
    client, model = _create_vlm_client()
    b64_png, _, _ = encode_png_to_base64(Path(snapshot.screenshot_path))

    user_prompt = (
        f"Audite a interface '{snapshot.fixture_name}' ({snapshot.image_width}x{snapshot.image_height}px).\n"
        f"Telemetria DOM coletada pelo Playwright:\n"
        f"{json.dumps(snapshot.dom_telemetry.model_dump(), indent=2, ensure_ascii=False)}"
    )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64_png}"},
                },
            ],
        },
    ]

    try:
        completion = await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.0,
            max_tokens=8192,
            response_format={"type": "json_object"},
        )
    except BadRequestError:
        completion = await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.0,
            max_tokens=8192,
        )

    raw_payload = _extract_model_payload(completion)
    clean_json = _extract_clean_json(raw_payload)
    report = VisualAuditReport.model_validate_json(clean_json)
    report.fixture_name = snapshot.fixture_name

    # Garante invariante deterministica de aprovacao
    has_blocking = any(d.severity in {"critical", "major"} for d in report.defects)
    if has_blocking or report.visual_quality_score < 90:
        report.passed = False

    return report


async def main() -> None:
    fixtures = write_default_fixtures()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    for name, html_path in fixtures.items():
        snapshot = await render_html_artifact(html_path, fixture_name=name)
        report = await audit_snapshot_with_vlm(snapshot)

        annotated_path = ARTIFACTS_DIR / f"{name}_annotated.png"
        report_path = ARTIFACTS_DIR / f"{name}_audit.json"

        annotate_defects_on_image(Path(snapshot.screenshot_path), report, annotated_path)
        report_path.write_text(
            json.dumps(report.model_dump(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        print("\n" + "=" * 76)
        print(
            f"FIXTURE: {name} | PASSED: {report.passed} | "
            f"SCORE: {report.visual_quality_score}/100 | DEFEITOS: {len(report.defects)}"
        )
        print(f"Imagem anotada: {annotated_path}")
        print("=" * 76)
        print(json.dumps(report.model_dump(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
