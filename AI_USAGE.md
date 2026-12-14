# AI use log

A record of which parts of this project were produced with an AI assistant (Claude, Anthropic), kept for academic declaration. Update it with each milestone.

| Date | Milestone | What the AI produced | What the author did |
| --- | --- | --- | --- |
| 2026-12-14 | Design | Draft design doc: architecture, schema additions, R1–R8 rule definitions, scoring formulas, evaluation plan, dataset table | Defined the research aim (EmeraldMind + ClaimVer-style explainability), chose datasets, will review and revise the design |
| 2026-12-14 | M1 | Initial code: `schema.py`, `retrieval.py`, `verify.py`, `rules/`, `scoring.py`, `proof.py`, `pipeline.py`, CLI, synthetic sample data, tests | To review, run and modify; owns all design decisions and thresholds |

## Notes for the write-up

- Rule thresholds (R5 age, R7 offset share, I/R/S values, verdict cut-offs) are initial guesses and must be tuned and justified by the author.
- The synthetic ACME data was written to exercise each rule. It is not evidence for any result.
