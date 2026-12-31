# Process log

Dated record of what was done, why, and what came out. Use it as source material for the methodology and evaluation sections; write those yourself.

## 2026-12-14 — Design

- **Aim:** extend EmeraldMind (KG-augmented greenwashing detection, WWW 2026) with ClaimVer-style (EMNLP Findings 2024) claim-level proofs that explain *why* a claim has no evidential weight.
- **Labels:** Supported / Weightless (+ reason code) / Unverifiable / Contradicted. Weightless replaces ClaimVer's "Extrapolatory".
- **Reason codes R1–R8** as deterministic graph checks (track record, self-attested, scope omission, vagueness, outdated, cherry-picking, offset reliance, boundary mismatch). R0 = inconclusive evidence (fallback).
- **Scoring:** ClaimVer TMS × independence × recency × specificity; ESG-KAS with asymmetric sigmoid (γ = 3 below zero, 1 above), divided by the number of claims. ClaimVer's own γ choice is ambiguous in the paper, so it was fixed here.
- **Decision:** the LLM only extracts and types claims; labels, reasons and scores are computed in code, so every verdict can be rechecked.
- Design doc: https://claude.ai/artifact/59qoS2ty3AGHLnbVVPswKN

## 2026-12-14 — Data sources checked

| Dataset | Use | Licence | Note |
| --- | --- | --- | --- |
| EmeraldData (HF `geoka/EmeraldData`) | main benchmark, 620 claims (225 GW / 395 not) | CC-BY-4.0 | semi-synthetic, LLM-assisted |
| GreenClaims (`datasets/green_claims.csv` in EmeraldMind repo) | real-world set, 51 claims, 37 (company, year) pairs | check | small |
| environmental_claims (Stammbach et al.) | claim filtering | CC-BY-NC-SA-4.0 | card lists 300 and 265 for val/test sizes |
| Motz et al. DAX40 | real reports for hand-labelling | V2 reported CC-BY-4.0 | confirm on KIT record |

- EmeraldData companies: 28 name strings, 21 companies after merging spellings. Amazon = 291/620 (47%); Amazon + Shell = 60%. → report results per company.
- EmeraldData contains companies (Nestlé, Adidas, H&M, Neste …) that are **not** in GreenClaims' 37 pairs, although the paper says claims were filtered to those pairs.
- Report years from GreenClaims: Amazon 2022, Shell 2023, Starbucks 2022, Lufthansa 2023.

## 2026-12-14 — M1: rules and scoring

- Built schema, R1–R8, scoring, proof objects; synthetic ACME graph with 12 claims, one per rule. All get the expected label.
- **Refinement:** R3 fires only when the claim does not name its scopes ("our emissions fell"), not for "Scope 1 emissions were X".
- **Open judgement:** R2 (self-attested) is strict; may need softening.

## 2026-12-14 — M2: extraction

- PDF/text → passages with page numbers and character offsets.
- Two extractors: LLM and rule-based baseline. A claim is kept only if its span occurs verbatim in the report (paraphrases dropped and logged).
- **Refinement:** R1 "no goal recorded" fires only if the company's own reports are in the graph (otherwise missing data looks like a missing commitment).

## 2026-12-14 — M3 (start): evidence graph from EmeraldMind's release

- Source: `datasets/data/kpis.tar.gz` and `text.tar.gz` in github.com/ai4greenwashing/EmeraldMind: 37 reports, 2,205 pages, 18,133 extracted KPI observations (15,684 achieved, 1,342 target, 635 baseline, 437 projection). 94% of KPI entries have type "other".
- Mapping to our KPI list: 1,423 achieved + 79 baseline + 115 target observations kept; the rest had units or titles outside the registry.
- **Data quality finding:** 215 KPI–year pairs had conflicting values (e.g. Starbucks 2022 scope 1: 358,500 vs 14.8 million; Shell scope 1 mixed with per-business figures). Rule: keep a value only with a strict majority; 146 ambiguous pairs dropped.
- Result graph: 35 organisations, 445 KPI observations, 69 goals.

## 2026-12-14 — First EmeraldData run (rule-based extractor)

| Setting | Coverage | Acc. (covered) | Macro-F1 (covered) |
| --- | --- | --- | --- |
| All rules | 40% | 0.422 | 0.297 |
| R2 off | 40% | 0.438 | 0.327 |

- Predicts "not greenwashing" almost never (4 times with R2 off).
- False alarms (R2 off, 140): R1 71, R4 45, R6 22.
- Rule-based extractor typed 440/620 claims as "vague" → too weak; LLM extractor needed.

## 2026-12-17 — Decisions

- AI use is permitted for the build; not for the literature review or report text.
- LLM: local model as the main method (Ollama, or a GPU server via the same OpenAI-compatible API); Anthropic API as a comparison on a sample.
- Repo: github.com/vaShuHallam/smokedetector-green (CI runs tests on every push).

## 2026-12-17 — Compute

- Laptop: i7-10510U, 16 GB RAM, no usable GPU → local runs only for small tests (~1 min per claim with a 7B model on CPU).
- Full runs on Google Colab GPU (school account), via `notebooks/colab_run.ipynb`; default model `qwen2.5:14b-instruct` on a T4.
- Comparison model: free hosted tier instead of a paid API. Default Groq `openai/gpt-oss-120b` (free tier ~1,000 requests/day); Gemini as alternative (free-tier prompts may be used for training; acceptable as reports are public). Client spaces calls and backs off on HTTP 429.

## 2026-12-21 — First Colab runs (T4, local `qwen2.5:14b-instruct`)

| Run | n | Coverage | Acc. (covered) | F1 GW | F1 not-GW | Claim types |
| --- | --- | --- | --- | --- | --- | --- |
| heuristic | 20 | 0.30 | 0.167 | 0.286 | 0.0 | vague 16, target 3, comparative 1 |
| llm_local | 20 | 0.40 | 0.250 | 0.400 | 0.0 | vague 13, kpi 4, target 3 |
| llm_local, R2 off | 20 | 0.40 | 0.250 | 0.400 | 0.0 | same |
| llm_local | 100 | 0.29 | 0.379 | 0.550 | 0.0 | vague 82, target 11, kpi 7 |

- **Finding:** the system never predicts "not greenwashing" (F1 = 0 in every run). Cause: "Supported" needs a KPI figure that matches the claim, but 82% of EmeraldData claims are qualitative (typed "vague"), so they can only be Weightless (R4) or Unverifiable.
- **Benchmark mismatch:** EmeraldData's "not greenwashing" often means *specific and verifiable* (e.g. a named R&D partnership), not *confirmed by evidence*. This system requires evidence.
- Gemini comparison not run yet: `gemini-3.8-flash` returned 503 (overloaded) then 429 (free quota used).
- Engineering fixes made during the runs: install `zstd` for Ollama; retry on 429/5xx; skip failed claims; stop after 5 failures in a row; keep Ollama alive when a cell is stopped.
- Gemini comparison model: `gemini-3-flash-preview` (3.8-flash was overloaded, then quota-limited). It is a thinking model: a 2,000-token budget truncated some JSON replies, so the budget was raised to 8,192 with `reasoning_effort: low`.
- Gemini free tier on `gemini-3-flash-preview` hit its quota (429) after ~17 claims; 4 of those replies were cut off (run used the old 2,000-token budget). The comparison sample needs a model with a higher free daily limit, several days, or paid usage.
- A run that failed on every claim overwrote the earlier good 100-claim local result. Fix: an early-stopped run now saves finished claims to `*.partial.json` and never overwrites the full result.

## 2026-12-21 — Text evidence (M3)

- **Why:** 82% of EmeraldData claims are qualitative, so KPI evidence alone can never support them; the system could not predict "not greenwashing".
- **How:** report pages from EmeraldMind's `text.tar.gz` split into ~900-character passages (7,786 passages, 35 organisations; 555/620 claims have report text). BM25 retrieves the top 3 passages within the claim's company; one LLM call judges each as supports / contradicts / neutral and must quote the sentence it relies on. A stance is kept only if the quote occurs verbatim in the passage; neutral passages are dropped (retrieval alone is not evidence).
- **Design change, R2:** with passages as evidence nearly every claim is backed only by the company's own report, so R2 would flag all of them. R2 now applies only to claims that need outside validation: target, offset, comparative, certification (`rules.R2_applies_to`). Rationale: a report can show what a company did, not that it beats peers, holds a label, or will meet a target.
- Spot check (no LLM): BM25 top passage was on-topic for sampled Delta claims (e.g. plastics claim → "reducing waste onboard", p. 36).
- Hosted comparison switched to Groq `openai/gpt-oss-120b` (free tier). Settings: 3,000 max tokens, reasoning_effort low, 12 s between calls to stay under ~8,000 tokens/minute. Comparison cell now runs both hosted and local models with text evidence on the same claims.

## 2026-12-24 — Hosted vs local, with text evidence (first 20 claims)

| Run | n | Coverage | Acc. (covered) | Acc. (all) | Macro-F1 (covered) |
| --- | --- | --- | --- | --- | --- |
| Groq `openai/gpt-oss-120b` + text | 20 | 0.65 | 0.462 | 0.300 | 0.462 |
| Local `qwen2.5:14b-instruct` + text | 20 | 0.85 | 0.471 | 0.400 | 0.440 |

- Text evidence works: coverage rose from 0.29–0.40 to 0.65–0.85, and macro-F1 is no longer capped by a zero "not greenwashing" F1, so the system now predicts both classes.
- Local 14B model ≈ hosted 120B model on this sample.
- Caveats: n = 20 (first rows; mostly Delta and Starbucks), so differences are noise. Majority-class baseline (always "not greenwashing") would score about 0.64 accuracy on the full set; results must be compared against it.
- Groq: the API's gateway returned 403 to Python's default User-Agent; fixed by sending an explicit one.

## 2026-12-25 — Faster reruns

- Every LLM answer is cached in Drive (`llm_cache/<provider>__<model>.jsonl`, keyed by model + prompts). Rerunning after a rule change, or resuming a crashed run, makes no new model calls. The cache is also a record of exactly what each model answered (useful for the write-up and reproducibility).
- Notebook: fixed results folder (`RESULTS_NAME`), a `RUNS` list, finished runs skipped unless `FORCE = True`; partial-limit runs saved with an `_n<LIMIT>` suffix so they never block a full run.
- Bug fixed on the way: model years given as text ("FY2022", "2022-2023") are parsed instead of failing the claim (3/620 claims affected in the first full local run).

## 2026-12-25 — Full EmeraldData runs (620 claims, local `qwen2.5:14b-instruct`, Colab)

| Run | Coverage | Acc. (covered) | Acc. (all) | Macro-F1 (covered) | F1 GW | F1 not-GW |
| --- | --- | --- | --- | --- | --- | --- |
| Rule-based extractor | 0.402 | 0.438 | 0.176 | 0.327 | 0.600 | 0.054 |
| LLM extractor, no text | 0.440 | 0.410 | 0.181 | 0.315 | 0.571 | 0.059 |
| LLM extractor + text evidence | 0.694 | 0.512 | 0.355 | 0.511 | 0.521 | 0.502 |

- Text evidence is the step that matters: coverage +25 points, macro-F1 0.31 → 0.51, and "not greenwashing" is now predicted (F1 0.06 → 0.50).
- The LLM extractor alone does not help over the rule-based one (0.315 vs 0.327 macro-F1).
- **Still below the majority-class baseline:** always predicting "not greenwashing" gives accuracy 395/620 = 0.637. The system is not yet better than that on accuracy; macro-F1 is the fairer comparison because of the 64/36 imbalance (baseline macro-F1 = 0.39).
- Per company (text run, accuracy on all claims): Amazon 0.40 (n=282), Shell 0.28 (76), Starbucks 0.37 (51), Lufthansa 0.33 (30), Nestlé 0.20 (30, coverage 0.23: no Nestlé report in EmeraldMind's release), Etihad 0.64 (11).

## 2026-12-25 — Error analysis (no-text run) and fixes

Precision of each rule when it flags greenwashing (base rate of greenwashing = 0.36):

| Rule | Correct flags | False alarms | Precision |
| --- | --- | --- | --- |
| R4 vague | 66 | 42 | 0.61 |
| R6 cherry-picked | 7 | 12 | 0.37 |
| R1 track record | 28 | 93 | 0.23 |
| R2 self-attested | 9 | 44 | 0.17 |
| R5 outdated | 8 | 40 | 0.17 |
| Contradicted (KPI) | 6 | 8 | 0.43 |

- **Bug found:** R5 fired 48 times, all on target claims. The LLM set a target claim's year to the target year (e.g. 2040), so the evidence looked 18 years out of date. Fix: a claim's period is never later than the reporting year; R5 no longer applies to targets.
- R1, R2 and R5 are below the base rate, i.e. worse than guessing. EmeraldData mostly treats stated targets as legitimate; strict R1 treats a target without baseline/milestones as weightless. This is a definitional disagreement, not only an error; to be discussed in the report.
- Added `rules.R1_mode` (strict | lenient: only a missed milestone counts).
- **Method change:** stratified dev/test split (30/70, seed 13). Rule variants are compared on dev only; final numbers reported once on test, to avoid tuning on the evaluation data.

## 2026-12-29 — Dev run A (base, after the R5 target-year fix)

| Run | Split | n | Coverage | Acc. (covered) | Acc. (all) | Macro-F1 (covered) | F1 GW | F1 not-GW |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llm_local_text, base | dev | 186 | 0.699 | 0.562 | 0.393 | 0.560 | 0.584 | 0.537 |

- Up from 0.511 macro-F1 on the full set before the fix (different sample, so indicative only). Majority baseline macro-F1 ≈ 0.39.
- Per company (dev, acc. all): Amazon 0.41 (n=78), Shell 0.30 (27), Starbucks 0.35 (17), Nestlé 0.31 (13, coverage 0.31).

## 2026-12-29 — Dev run B (R1 lenient)

| Run | Coverage | Acc. (covered) | Macro-F1 (covered) | F1 GW | F1 not-GW |
| --- | --- | --- | --- | --- | --- |
| base (R1 strict) | 0.699 | 0.562 | 0.560 | 0.584 | 0.537 |
| R1 lenient | 0.677 | 0.564 | 0.563 | 0.580 | 0.546 |

- No real difference (+0.003 macro-F1 is about half a claim on 186). Lenient R1 mostly moves flagged targets to "unverifiable" (coverage −2 points), not to "not greenwashing".
- **Decision:** keep R1 strict. It explains more (names the missing baseline/milestones) at no measurable cost. Report lenient as an ablation.

## 2026-12-29 — Dev error analysis (text run, base)

| Source of a greenwashing flag | Correct | Wrong | Precision |
| --- | --- | --- | --- |
| R4 vague | 25 | 8 | 0.76 |
| R2 self-attested | 11 | 26 | 0.30 |
| R1 track record | 10 | 25 | 0.29 |
| R6 cherry-picked | 2 | 10 | 0.17 |
| Contradiction from report passages only | 1 | 5 | 0.17 |
| "Supported" (→ not greenwashing) | 33 correct | 9 wrong | 0.79 |

- **Targets drive most false alarms:** 39 target claims in dev, 72% labelled not-greenwashing in EmeraldData; R1 and R2 flag almost all of them. Lenient R1 alone could not help because R2 still applies to targets.
- R6 fires on year-on-year changes in related KPIs that EmeraldData does not treat as cherry-picking.
- The LLM judge often calls a passage with a *different* number a contradiction (e.g. a claim about one programme vs. a figure for another).
- New switches: `text.contradictions` (false = passages may only support) and notebook `VARIANTS` to compare several rule settings in one run.

## 2026-12-29 — Dev ablation of the three fixes (186 claims)

| Variant | Coverage | Acc. (covered) | Acc. (all) | Macro-F1 | F1 GW | F1 not-GW |
| --- | --- | --- | --- | --- | --- | --- |
| base | 0.699 | 0.562 | 0.393 | 0.560 | 0.584 | 0.537 |
| no passage contradictions | 0.677 | 0.571 | 0.387 | 0.571 | 0.591 | 0.550 |
| no R6 | 0.699 | 0.585 | 0.409 | 0.584 | 0.597 | 0.571 |
| targets (R1 lenient, R2 not on targets) | 0.677 | 0.659 | 0.446 | 0.652 | 0.606 | 0.699 |
| **all three** | 0.656 | **0.721** | **0.473** | **0.708** | 0.646 | 0.770 |

- Each fix helps on its own and they add up: macro-F1 0.56 → 0.71. Accuracy on covered claims (0.72) now beats the majority-class baseline (0.64).
- Biggest single effect: treating published targets as legitimate commitments (+0.09). This is a definitional choice aligned with EmeraldData, not just tuning; it must be justified in the report.
- **Chosen configuration ("final")** = all three: `rules.R1_mode=lenient`, `rules.R2_applies_to=[offset,comparative,certification]`, `rules.disabled=[R6]`, `text.contradictions=false`.
- Risk of overfitting: three decisions chosen on 186 dev claims; the test split (434 claims) is untouched and will be run once.

## 2026-12-29 — Final test run (434 held-out claims, run once)

| Configuration | Coverage | Acc. (covered) | Acc. (all) | Macro-F1 (covered) | F1 GW | F1 not-GW |
| --- | --- | --- | --- | --- | --- | --- |
| base | 0.691 | 0.493 | 0.341 | 0.493 | 0.493 | 0.493 |
| **final** | 0.650 | **0.663** | **0.431** | **0.638** | 0.541 | 0.734 |
| Majority class ("not greenwashing") | 1.00 | ≈0.64 | ≈0.64 | ≈0.39 | 0 | ≈0.78 |

- The fixes chosen on dev hold up on unseen claims: +0.145 macro-F1 on test vs +0.148 on dev.
- Test macro-F1 (0.64) is lower than dev (0.71): the expected optimism from choosing settings on dev. The test figure is the one to report.
- Final system beats the majority baseline on macro-F1 (0.64 vs 0.39). On accuracy it is about equal to the baseline on covered claims and abstains on 35% — report both.
- Configuration frozen after this run.

## 2026-12-31 — Hosted vs local model, same 100 claims (base rules)

| Model | n | Coverage | Acc. (covered) | Macro-F1 (covered) | F1 GW | F1 not-GW |
| --- | --- | --- | --- | --- | --- | --- |
| Groq `openai/gpt-oss-120b` + text | 99 | 0.525 | 0.558 | 0.528 | 0.410 | 0.646 |
| Local `qwen2.5:14b-instruct` + text | 100 | 0.620 | 0.581 | 0.558 | 0.458 | 0.658 |

- Run with the older notebook: first 100 claims of the full set (not the test split) and base rule settings. Same claims and rules for both models, so the comparison of models is fair.
- The free local 14B model matches or beats the hosted 120B model: higher coverage (+9.5 points), slightly higher accuracy and macro-F1. Groq judged fewer passages as supporting/contradicting.
- Groq free tier completed 99/100 claims (1 failed). Paid Groq upgrades were unavailable ("high demand"), so the free tier was used.

## 2026-12-31 — Hand-labelling set

- 40 claims from the **test** split (seed 2026), only from companies with report text: 15 greenwashing / 25 not (dataset balance), at most 10 per company per class. Amazon 19, Shell 7, Starbucks 3, HSBC UK 2, others 1 each.
- Each row shows the claim and the top-3 BM25 report passages (the same retrieval the system uses), but **not** the system's label or EmeraldData's gold label, so the labels are blind.
- Annotator fills: Greenwashing? (Yes/No/Unsure), Label (Supported/Weightless/Unverifiable/Contradicted), Reason code (none, R0–R8), Notes.
- Claim ids: `data/labelling/sample_ids.json`; sheet built by `data/labelling/build_sheet.py`. Sheet: https://claude.ai/artifact/CEaLYHauxw9CFvZha9QoJN
- Planned analysis: agreement of the system's label and reason codes with the human labels (Cohen's kappa, per-code precision/recall), and of the human Yes/No with EmeraldData's gold.
