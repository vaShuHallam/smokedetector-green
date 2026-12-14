# Design

The full design document is maintained as a Claude Doc:
https://claude.ai/artifact/59qoS2ty3AGHLnbVVPswKN

Summary of decisions reflected in the code (v0.1):

- Labels: Supported, Weightless (with reason codes), Unverifiable, Contradicted.
- Label order: any contradicting evidence -> Contradicted; else any rule fired -> Weightless; else supporting evidence -> Supported; else relevant evidence -> Weightless (R0); else Unverifiable.
- R3 fires only when the claim does not name its scopes (or is a neutrality claim). "Scope 1 emissions were X" is not an omission; "our emissions fell to X" covering scopes 1-2 is.
- KPI observations are not compared with a target's value; R1 judges targets.
- The report weight uses the evidence that drives the label (contradicting evidence for Contradicted, the rest otherwise).
- ESG-KAS divides the weighted sum by the number of claims.
