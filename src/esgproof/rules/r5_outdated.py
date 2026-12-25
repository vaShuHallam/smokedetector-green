"""R5: outdated evidence."""

from __future__ import annotations

from typing import Optional

from ..schema import ClaimType
from .base import Rule, RuleContext, RuleResult


def check(ctx: RuleContext) -> Optional[RuleResult]:
    if ctx.claim.claim_type == ClaimType.TARGET or not ctx.evidence:  # targets are about the future
        return None
    max_age = ctx.cfg["rules"]["R5_max_age_years"]
    newest = max(e.evidence_year for e in ctx.evidence)
    age = ctx.claim.period - newest
    if age <= max_age:
        return None
    return RuleResult(
        code="R5",
        name="Outdated evidence",
        detail=f"The newest evidence is from {newest}, {age} years before the claim's period ({ctx.claim.period}); limit is {max_age}.",
        params={"newest_evidence_year": newest, "age_years": age, "max_age_years": max_age},
        evidence_ids=[e.node_id for e in ctx.evidence if e.evidence_year == newest],
    )


RULE = Rule(
    code="R5",
    name="Outdated evidence",
    greenwashing_type="No proof",
    check=check,
    counterfactual="Report the figure for the claim's own reporting period.",
)
