"""Weightlessness rules R1-R8.

Each rule is a deterministic check on a claim's evidence. Rules run in order
and a claim can carry several reason codes. R0 is the fallback used by the
labeller when evidence is relevant but no rule explains why it falls short.
"""

from __future__ import annotations

from .base import Rule, RuleContext, RuleResult
from . import (
    r1_track_record,
    r2_self_attested,
    r3_scope_omission,
    r4_vague,
    r5_outdated,
    r6_cherry_pick,
    r7_offsets,
    r8_boundary,
)

RULES: list[Rule] = [
    r1_track_record.RULE,
    r2_self_attested.RULE,
    r3_scope_omission.RULE,
    r4_vague.RULE,
    r5_outdated.RULE,
    r6_cherry_pick.RULE,
    r7_offsets.RULE,
    r8_boundary.RULE,
]

R0 = Rule(
    code="R0",
    name="Inconclusive evidence",
    greenwashing_type="No proof",
    check=lambda ctx: None,
    counterfactual="Disclose a figure that directly matches the claim's KPI, scope and period.",
)

RULES_BY_CODE = {r.code: r for r in [*RULES, R0]}


def run_rules(ctx: RuleContext) -> list[RuleResult]:
    results = []
    disabled = set(ctx.cfg.get("rules", {}).get("disabled", []) or [])
    for rule in RULES:
        if rule.code in disabled:
            continue
        res = rule.check(ctx)
        if res is not None:
            res.greenwashing_type = rule.greenwashing_type
            results.append(res)
    return results


__all__ = ["RULES", "RULES_BY_CODE", "R0", "Rule", "RuleContext", "RuleResult", "run_rules"]
