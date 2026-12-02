import asyncio
import base64
import io
import json
from pathlib import Path
from typing import Literal

from PIL import Image
from playwright.async_api import async_playwright
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).parent
FIXTURES_DIR = BASE_DIR / "fixtures"
ARTIFACTS_DIR = BASE_DIR / "artifacts"


BROKEN_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8" />
  <title>Cluster Telemetry — Broken UI Fixture</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: Inter, system-ui, sans-serif; }
    body { background: #0f172a; color: #f8fafc; padding: 32px; }
    .header {
      display: flex; justify-content: space-between; align-items: center;
      background: #1e293b; padding: 20px 24px; border-radius: 12px; position: relative;
    }
    /* DEFEITO 1 (Contrast Violation): texto cinza medio sobre fundo cinza claro */
    .subtitle {
      background: #94a3b8; color: #7c8796; padding: 4px 10px;
      border-radius: 6px; font-size: 13px; margin-top: 6px; display: inline-block;
    }
    /* DEFEITO 2 (Overlapping Elements): botao absoluto sobrepoe o card de KPI */
    .btn-deploy {
      position: absolute; top: 122px; left: 195px; z-index: 20;
      background: #ef4444; color: #ffffff; border: none; padding: 12px 18px;
      border-radius: 8px; font-weight: 700; cursor: pointer;
    }
    .grid {
      display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; margin-top: 24px;
    }
    .card {
      background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 20px;
    }
    /* DEFEITO 3 (Alignment Drift): deslocamento vertical quebra alinhamento do grid */
    .card-misaligned { margin-top: 42px; }
    .kpi-value { font-size: 32px; font-weight: 800; margin-top: 10px; color: #38bdf8; }
    /* DEFEITO 4 (Layout Overflow / Clipping): tabela fixa de 760px cortada dentro de container 460px */
    .table-wrapper {
      margin-top: 24px; width: 460px; overflow: hidden;
      background: #1e293b; border-radius: 12px; padding: 16px; border: 1px solid #334155;
    }
    table { width: 760px; border-collapse: collapse; }
    th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid #334155; }
  </style>
</head>
<body>
  <header class="header">
    <div>
      <h1>Kubernetes Production Cluster — Manaus-01</h1>
      <span class="subtitle">Cluster Health Telemetry &amp; Node Pool Status</span>
    </div>
    <button id="deploy-btn" class="btn-deploy">Restart Ingress Controller</button>
  </header>

  <section class="grid">
    <div id="kpi-cpu" class="card">
      <div>CPU Utilization</div>
      <div id="kpi-cpu-val" class="kpi-value">42.8%</div>
    </div>
    <div id="kpi-mem" class="card card-misaligned">
      <div>Memory Pressure</div>
      <div class="kpi-value">18.4 / 32 GB</div>
    </div>
    <div id="kpi-err" class="card">
      <div>5xx Error Rate</div>
      <div class="kpi-value">0.02%</div>
    </div>
  </section>

  <section id="nodes-table-box" class="table-wrapper">
    <table>
      <thead>
        <tr>
          <th>Node Name</th>
          <th>Kernel</th>
          <th>Pod Count</th>
          <th>P99 Latency (Clipped)</th>
          <th>Status (Clipped)</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>cachy-worker-01</td>
          <td>6.18.2-cachyos</td>
          <td>34 / 110</td>
          <td>11.4 ms</td>
          <td>READY</td>
        </tr>
      </tbody>
    </table>
  </section>
</body>
</html>
"""


CLEAN_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8" />
  <title>Cluster Telemetry — Clean UI Fixture</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: Inter, system-ui, sans-serif; }
    body { background: #0f172a; color: #f8fafc; padding: 32px; }
    .header {
      display: flex; justify-content: space-between; align-items: center;
      background: #1e293b; padding: 20px 24px; border-radius: 12px;
    }
    .subtitle {
      background: #334155; color: #e2e8f0; padding: 4px 10px;
      border-radius: 6px; font-size: 13px; margin-top: 6px; display: inline-block;
    }
    .btn-deploy {
      background: #2563eb; color: #ffffff; border: none; padding: 12px 18px;
      border-radius: 8px; font-weight: 700; cursor: pointer;
    }
    .grid {
      display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; margin-top: 24px;
    }
    .card {
      background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 20px;
    }
    .kpi-value { font-size: 32px; font-weight: 800; margin-top: 10px; color: #38bdf8; }
    .table-wrapper {
      margin-top: 24px; width: 100%;
      background: #1e293b; border-radius: 12px; padding: 16px; border: 1px solid #334155;
    }
    table { width: 100%; border-collapse: collapse; }
    th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid #334155; }
  </style>
</head>
<body>
  <header class="header">
    <div>
      <h1>Kubernetes Production Cluster — Manaus-01</h1>
      <span class="subtitle">Cluster Health Telemetry &amp; Node Pool Status</span>
    </div>
    <button id="deploy-btn" class="btn-deploy">Restart Ingress Controller</button>
  </header>

  <section class="grid">
    <div id="kpi-cpu" class="card">
      <div>CPU Utilization</div>
      <div id="kpi-cpu-val" class="kpi-value">42.8%</div>
    </div>
    <div id="kpi-mem" class="card">
      <div>Memory Pressure</div>
      <div class="kpi-value">18.4 / 32 GB</div>
    </div>
    <div id="kpi-err" class="card">
      <div>5xx Error Rate</div>
      <div class="kpi-value">0.02%</div>
    </div>
  </section>

  <section id="nodes-table-box" class="table-wrapper">
    <table>
      <thead>
        <tr>
          <th>Node Name</th>
          <th>Kernel</th>
          <th>Pod Count</th>
          <th>P99 Latency</th>
          <th>Status</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>cachy-worker-01</td>
          <td>6.18.2-cachyos</td>
          <td>34 / 110</td>
          <td>11.4 ms</td>
          <td>READY</td>
        </tr>
      </tbody>
    </table>
  </section>
</body>
</html>
"""


class DomGeometryTelemetry(BaseModel):
    viewport_width: int
    viewport_height: int
    overflow_containers: list[dict[str, int | str]] = Field(default_factory=list)
    button_kpi_overlaps: list[dict[str, float | str]] = Field(default_factory=list)
    card_top_positions: dict[str, float] = Field(default_factory=dict)


class RenderedSnapshot(BaseModel):
    fixture_name: Literal["broken_dashboard", "clean_dashboard"]
    html_path: str
    screenshot_path: str
    image_width: int
    image_height: int
    base64_bytes: int
    dom_telemetry: DomGeometryTelemetry


def write_default_fixtures() -> dict[Literal["broken_dashboard", "clean_dashboard"], Path]:
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    broken_path = FIXTURES_DIR / "broken_dashboard.html"
    clean_path = FIXTURES_DIR / "clean_dashboard.html"

    broken_path.write_text(BROKEN_DASHBOARD_HTML, encoding="utf-8")
    clean_path.write_text(CLEAN_DASHBOARD_HTML, encoding="utf-8")

    return {
        "broken_dashboard": broken_path,
        "clean_dashboard": clean_path,
    }


def encode_png_to_base64(image_path: Path) -> tuple[str, int, int]:
    """Valida a integridade da imagem com Pillow e retorna (base64_str, width, height)."""
    raw_bytes = image_path.read_bytes()
    with Image.open(io.BytesIO(raw_bytes)) as img:
        img.verify()
    with Image.open(io.BytesIO(raw_bytes)) as img_loaded:
        width, height = img_loaded.size
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    return b64, width, height


async def render_html_artifact(
    html_path: Path,
    fixture_name: Literal["broken_dashboard", "clean_dashboard"],
    viewport_width: int = 1280,
    viewport_height: int = 800,
) -> RenderedSnapshot:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    screenshot_path = ARTIFACTS_DIR / f"{fixture_name}.png"

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            viewport={"width": viewport_width, "height": viewport_height},
            device_scale_factor=1,
        )
        page = await context.new_page()
        await page.goto(html_path.resolve().as_uri(), wait_until="networkidle")

        telemetry_raw = await page.evaluate(
            """() => {
                const overflows = [];
                document.querySelectorAll('section, div').forEach((el) => {
                    if (el.scrollWidth > el.clientWidth + 1) {
                        overflows.push({
                            id: el.id || el.className || el.tagName,
                            clientWidth: el.clientWidth,
                            scrollWidth: el.scrollWidth
                        });
                    }
                });

                const overlaps = [];
                const btn = document.getElementById('deploy-btn');
                const kpiVal = document.getElementById('kpi-cpu-val');
                if (btn && kpiVal) {
                    const r1 = btn.getBoundingClientRect();
                    const r2 = kpiVal.getBoundingClientRect();
                    const overlapX = Math.max(0, Math.min(r1.right, r2.right) - Math.max(r1.left, r2.left));
                    const overlapY = Math.max(0, Math.min(r1.bottom, r2.bottom) - Math.max(r1.top, r2.top));
                    if (overlapX > 0 && overlapY > 0) {
                        overlaps.push({
                            elementA: 'deploy-btn',
                            elementB: 'kpi-cpu-val',
                            overlapAreaPx: Math.round(overlapX * overlapY)
                        });
                    }
                }

                const cardTops = {};
                ['kpi-cpu', 'kpi-mem', 'kpi-err'].forEach((id) => {
                    const el = document.getElementById(id);
                    if (el) {
                        cardTops[id] = Math.round(el.getBoundingClientRect().top);
                    }
                });

                return {
                    viewport_width: window.innerWidth,
                    viewport_height: window.innerHeight,
                    overflow_containers: overflows,
                    button_kpi_overlaps: overlaps,
                    card_top_positions: cardTops
                };
            }"""
        )

        await page.screenshot(path=str(screenshot_path), full_page=True)
        await browser.close()

    b64_str, width, height = encode_png_to_base64(screenshot_path)
    return RenderedSnapshot(
        fixture_name=fixture_name,
        html_path=str(html_path),
        screenshot_path=str(screenshot_path),
        image_width=width,
        image_height=height,
        base64_bytes=len(b64_str),
        dom_telemetry=DomGeometryTelemetry.model_validate(telemetry_raw),
    )


async def main() -> None:
    fixtures = write_default_fixtures()
    for name, path in fixtures.items():
        snapshot = await render_html_artifact(path, fixture_name=name)
        print(f"\n=== RENDER SNAPSHOT: {name} ===")
        print(json.dumps(snapshot.model_dump(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
