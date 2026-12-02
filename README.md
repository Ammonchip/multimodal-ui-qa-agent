# Multimodal UI QA & Self-Healing Agent (VLM + Playwright + LangGraph)

Agente autônomo de auditoria visual e autocorreção de interfaces web construído com **Playwright (Chromium Headless)**, **Vision-Language Models (VLM)** via endpoint OpenAI-compatível (NVIDIA NIM), contratos estruturados em **Pydantic v2**, anotação de *bounding boxes* em **Pillow** e orquestração cíclica em **LangGraph**.

---

## Arquitetura do Loop de Autocorreção

```mermaid
flowchart TD
    Start([HTML/CSS Input]) --> Render[Node: render<br/>Playwright 1280x800 + DOM Geometry]
    Render -->|PNG Base64 + Telemetria DOM| Audit[Node: audit<br/>VLM Critic + Pydantic VisualAuditReport]
    Audit -->|Pillow Bounding Boxes| Annotate[artifacts/self_heal/iter_N_annotated.png]
    Audit --> Router{passed ou<br/>max_iterations?}

    Router -->|passed=True| Done([final_fixed.html Aprovado])
    Router -->|passed=False| Patch[Node: patch_code<br/>Reescrita CSS Grid/Flexbox/Contrast]
    Patch -->|iteration + 1| Render
```

---

## Decisões de Engenharia

1. **Grounding Híbrido (Visão + Telemetria DOM):** O VLM recebe simultaneamente a captura PNG codificada em Base64 e métricas determinísticas extraídas via `page.evaluate()` (`scrollWidth > clientWidth`, colisões `getBoundingClientRect()` e coordenadas `top` dos cards), reduzindo alucinações espaciais.
2. **Saída Estruturada Resiliente a Reasoning Tokens:** O parser remove blocos `<think>...</think>` e cercas Markdown antes de validar o contrato `VisualAuditReport` no Pydantic v2, garantindo invariantes determinísticas (`passed=False` sempre que houver defeito `critical`/`major` ou `visual_quality_score < 90`).
3. **Anotação Visual Explicável (`Pillow`):** Coordenadas normalizadas `[x_min, y_min, x_max, y_max]` (`0..1000`) são projetadas sobre a resolução real (`1280x800`) com etiquetas por severidade para inspeção humana e auditoria de regressão.
4. **Loop Fechado com Convergência Limitada (`StateGraph`):** O grafo LangGraph encadeia `render` → `audit` → `patch_code` → `render` até atingir aprovação visual ou o teto `max_iterations`, registrando `score_history` a cada ciclo.

---

## Estrutura Incremental do Projeto

| Arquivo | Etapa | Descrição |
| :--- | :--- | :--- |
| `step1_ui_renderer.py` | Passo 1 | Gerador de *fixtures* (`broken_dashboard` e `clean_dashboard`), renderização Playwright headless (`1280x800`) e extração de telemetria geométrica do DOM. |
| `step2_vlm_critic.py` | Passo 2 | Crítico Visual Multimodal com `VisualAuditReport` (Pydantic v2) e renderização de *bounding boxes* via `Pillow`. |
| `step3_self_correcting_qa.py` | Passo 3 | Grafo LangGraph cíclico (`render` → `audit` → `patch_code`) que corrige defeitos CSS/HTML automaticamente até atingir `passed=True`. |
| `step4_eval_harness.py` | Passo 4 | Suíte de avaliação determinística (`pytest` / CLI) e validação *end-to-end* (`--live`) comparando o VLM ao *ground truth* geométrico do DOM. |

---

## Configuração e Execução

### 1. Instalação de Dependências

```bash
uv sync
uv run playwright install chromium
cp .env.example .env
# Edite .env e preencha NVIDIA_API_KEY
```

### 2. Executar Auditoria Visual (Passo 2)

```bash
uv run --env-file .env step2_vlm_critic.py
```

### 3. Executar Loop de Autocorreção (Passo 3)

```bash
uv run --env-file .env step3_self_correcting_qa.py
```

### 4. Executar Suíte de Avaliação (Passo 4)

Testes determinísticos offline (ground truth DOM, parser VLM, anotador Pillow e convergência do grafo):

```bash
uv run pytest -v step4_eval_harness.py
```

Avaliação completa incluindo auditoria e autocorreção *live* no NVIDIA NIM:

```bash
uv run --env-file .env step4_eval_harness.py --live --output eval_report.json
```
