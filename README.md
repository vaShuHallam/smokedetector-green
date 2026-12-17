# esg-proof

Explainable, reason-coded evidence assessment of ESG sustainability claims over a knowledge graph.

Each claim in a report gets a label and a proof object. The labels are **Supported**, **Weightless**, **Unverifiable** or **Contradicted**. A Weightless claim always carries one or more reason codes explaining *why* its evidence cannot carry it. Reasons and scores are computed deterministically, so every verdict can be rechecked without rerunning a language model.

It builds on [EmeraldMind](https://arxiv.org/abs/2512.11506), which provides the KG-augmented greenwashing detection and evidence stores, and on [ClaimVer](https://arxiv.org/abs/2403.09724), which provides claim-level verification and the attribution score.

## Status

- **M1 (done):** schema, rules R1–R8, scoring and proof objects, tested on a synthetic graph.
- **M2 (done, needs real-data runs):** PDF parsing, claim extraction with an LLM or a rule-based baseline, span validation, EmeraldData loader and metrics.
- **M3 (next):** build the evidence graph from real reports (KPI tables) and adapt EmeraldGraph/EmeraldDB.

See `docs/design.md`.

## Quick start

```bash
pip install -e ".[dev,llm]"
pytest

# Assess hand-written claims against the sample graph
python -m esgproof assess data/samples/acme_graph.json data/samples/acme_claims.json

# Extract claims from a report, then assess them
python -m esgproof extract data/samples/acme_report_2025.txt --org acme --period 2025 --out claims.json
python -m esgproof assess data/samples/acme_graph.json claims.json --json > out.json
```

### Real reports with the LLM extractor

Local model (default, free): install [Ollama](https://ollama.com), then

```bash
ollama pull qwen2.5:7b-instruct
python -m esgproof extract report.pdf --org acme --period 2024 --name "ACME plc" \
    --extractor llm --max-passages 20 --out claims.json
```

GPU machine: run Ollama or vLLM there, set `base_url` and `model` under `llm.providers.gpu` in `config/default.yaml`, and add `--provider gpu`.

Hosted comparison (free tiers): `cp .env.example .env`, put `GROQ_API_KEY` or `GEMINI_API_KEY` in `.env` (never commit it), add `--provider groq` or `--provider gemini`. Free-tier limits change; check the provider's page before a large run.

`--max-passages` caps API calls while you test. Every kept claim's span is checked to occur verbatim in the report; anything else is logged under `_extraction.dropped`.

### Full runs on a Colab GPU

[Open `notebooks/colab_run.ipynb` in Colab](https://colab.research.google.com/github/vaShuHallam/smokedetector-green/blob/main/notebooks/colab_run.ipynb). It clones this repo and EmeraldMind's data, builds the graph, starts Ollama, runs the baseline, local LLM and R2-off runs (plus an optional API sample), and saves everything to Google Drive.

### EmeraldData

Download `emerald_data.csv` from the Hugging Face dataset `geoka/EmeraldData` (CC-BY-4.0), then:

```bash
python -m esgproof eval-emerald emerald_data.csv --extractor heuristic --out results_heuristic.json
python -m esgproof eval-emerald emerald_data.csv --extractor llm --limit 50 --out results_llm.json
```

Until the evidence graph exists (M3), only claims judged on their wording alone (R4) get a verdict, so coverage will be low. That is expected. `type_vs_reason` in the output cross-tabulates EmeraldData's "Type N" justifications against the fired reason codes.

## Reason codes

| Code | Reason | Fires when |
| --- | --- | --- |
| R0 | Inconclusive evidence | Relevant evidence exists but nothing confirms or refutes the claim (fallback) |
| R1 | Commitment without track record | Target has no goal record, baseline, interim milestones or progress data; or a milestone was missed |
| R2 | Self-attested only | All supporting evidence is the company's own unassured documents |
| R3 | Scope omission | An emissions claim presents scope 1–2 as "our emissions" while scope 3 is larger |
| R4 | No measurable referent | Vague wording ("eco-friendly") with no KPI or goal behind it |
| R5 | Outdated evidence | Newest evidence is more than N years older than the claim's period |
| R6 | Cherry-picked metric | A related KPI in the same category worsened in the same period |
| R7 | Offset reliance | Offsets cover more than X% of the claimed reduction or gross emissions |
| R8 | Boundary mismatch | The claim's unit or boundary differs from the reported data |

Thresholds live in `config/default.yaml` and are copied into each reason's `params`.

## Scoring

```
TMS_e   = α·SS_e + β·EPR_e                 (ClaimVer)
w_e     = TMS_e · I_e · R_e · S_e          (independence, recency, specificity)
W_i     = max_e w_e
ESG-KAS = σ( (1/n) Σ_i W_i · cs(y_i) ),    γ = 3 below zero, 1 above
```

`SS` defaults to a bag-of-words cosine so tests need no model. Pass `similarity=` to `assess()` to use sentence embeddings.

## Layout

```
src/esgproof/
  schema.py      graph node models + EvidenceGraph
  retrieval.py   evidence retrieval (path search in M3)
  verify.py      supports / contradicts / neutral per evidence item
  rules/         R1–R8, one module each
  scoring.py     TMS, I/R/S, ESG-KAS
  proof.py       proof objects, rationale and counterfactual templates
  pipeline.py    assess() -> ReportAssessment
  extract/       pdf.py (passages + offsets), llm.py (clients), claims.py (extractors + validation)
  datasets/      emerald.py (EmeraldData loader)
  evaluate.py    binary metrics with abstention, Type vs reason table
config/default.yaml
data/samples/    synthetic ACME graph and claims (fictional company)
tests/
```

## Data

The sample data is synthetic. For the real datasets (EmeraldData, GreenClaims, environmental_claims, Motz et al. DAX40), their licences and how they map to these labels, see `docs/design.md`.

## Process log

Steps, decisions and results are recorded in `docs/process_log.md`.

## AI use

Parts of this codebase were drafted with an AI assistant. See `AI_USAGE.md`.
