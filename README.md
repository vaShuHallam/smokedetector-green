# esg-proof

Explainable, reason-coded evidence assessment of ESG sustainability claims over a knowledge graph.

Each claim in a report gets a label and a proof object. The labels are **Supported**, **Weightless**, **Unverifiable** or **Contradicted**. A Weightless claim always carries one or more reason codes explaining *why* its evidence cannot carry it. Reasons and scores are computed deterministically, so every verdict can be rechecked without rerunning a language model.

It builds on [EmeraldMind](https://arxiv.org/abs/2512.11506), which provides the KG-augmented greenwashing detection and evidence stores, and on [ClaimVer](https://arxiv.org/abs/2403.09724), which provides claim-level verification and the attribution score.

## Status

Milestone 1 of 6: schema, rules R1–R8, scoring and proof objects, tested on a synthetic graph. Claim extraction with an LLM (M2) and the EmeraldGraph/EmeraldDB adapters (M3) come next. See `docs/design.md`.

## Quick start

```bash
pip install -e ".[dev]"
pytest
python -m esgproof data/samples/acme_graph.json data/samples/acme_claims.json
python -m esgproof data/samples/acme_graph.json data/samples/acme_claims.json --json > out.json
```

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
config/default.yaml
data/samples/    synthetic ACME graph and claims (fictional company)
tests/
```

## Data

The sample data is synthetic. For the real datasets (EmeraldData, GreenClaims, environmental_claims, Motz et al. DAX40), their licences and how they map to these labels, see `docs/design.md`.

## AI use

Parts of this codebase were drafted with an AI assistant. See `AI_USAGE.md`.
