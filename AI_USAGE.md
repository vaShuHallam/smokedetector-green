# AI use log

A record of which parts of this project were produced with an AI assistant (Claude, Anthropic), kept for academic declaration. Update it with each milestone.

| Date | Milestone | What the AI produced | What the author did |
| --- | --- | --- | --- |
| 2026-12-14 | Design | Draft design doc: architecture, schema additions, R1–R8 rule definitions, scoring formulas, evaluation plan, dataset table | Defined the research aim (EmeraldMind + ClaimVer-style explainability), chose datasets, will review and revise the design |
| 2026-12-14 | M1 | Initial code: `schema.py`, `retrieval.py`, `verify.py`, `rules/`, `scoring.py`, `proof.py`, `pipeline.py`, CLI, synthetic sample data, tests | To review, run and modify; owns all design decisions and thresholds |

| 2026-12-14 | M2 | `extract/` (PDF parsing, LLM and heuristic extractors, span validation), `datasets/emerald.py`, `evaluate.py`, CLI subcommands, sample report text, tests; R1 refinement (no "missing goal" when the company's reports are absent) | To run on real reports and EmeraldData, review extraction quality, and decide the Type -> reason-code mapping |

| 2026-12-17 | M3 | Local/GPU LLM connector (OpenAI-compatible: Ollama, vLLM), provider switch, process log | Chooses models and compute |
| 2026-12-14 | M3 (start) | `adapters/emeraldmind.py` (unit normalisation, title->KPI mapping, majority rule for conflicting values), `build-graph` command, rule switches for ablations, first EmeraldData run | Decide R1/R4 changes, run the LLM extractor, interpret results |

## Policy

AI use is permitted for the build. The literature review and report are written by the author; AI is used only to record process details (`docs/process_log.md`).

## Notes for the write-up

- Rule thresholds (R5 age, R7 offset share, I/R/S values, verdict cut-offs) are initial guesses and must be tuned and justified by the author.
- The LLM extraction prompt (`extract/claims.py`, `SYSTEM_PROMPT`) is part of the method and should be described and justified in the write-up.
- The synthetic ACME data was written to exercise each rule. It is not evidence for any result.
