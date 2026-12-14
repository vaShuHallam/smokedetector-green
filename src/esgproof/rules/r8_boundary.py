"""R8: boundary, unit or period mismatch."""

from __future__ import annotations

from typing import Optional

from .base import Rule, RuleContext, RuleResult


def _norm(s: Optional[str]) -> Optional[str]:
    return s.strip().lower().replace(" ", "") if s else None


def check(ctx: RuleContext) -> Optional[RuleResult]:
    c = ctx.claim
    if c.claimed_unit is None and c.claimed_boundary is None:
        return None
    mismatches = []
    ids = []
    for kpi in c.kpis:
        for o in ctx.graph.observations(c.org, kpi=kpi, period=c.period):
            if c.claimed_unit and _norm(c.claimed_unit) != _norm(o.unit):
                mismatches.append(f"{o.id}: unit {o.unit!r} vs claimed {c.claimed_unit!r}")
                ids.append(o.id)
            if c.claimed_boundary and o.boundary and _norm(c.claimed_boundary) != _norm(o.boundary):
                mismatches.append(f"{o.id}: boundary {o.boundary!r} vs claimed {c.claimed_boundary!r}")
                ids.append(o.id)
    if not mismatches:
        return None
    return RuleResult(
        code="R8",
        name="Boundary mismatch",
        detail="The claim and its evidence measure different things: " + "; ".join(mismatches) + ".",
        params={"mismatches": mismatches},
        evidence_ids=sorted(set(ids)),
    )


RULE = Rule(
    code="R8",
    name="Boundary mismatch",
    greenwashing_type="Fibbing risk",
    check=check,
    counterfactual="State the figure with the same boundary, unit and period as the reported data.",
)
