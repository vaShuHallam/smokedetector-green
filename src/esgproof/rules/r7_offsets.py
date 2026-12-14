"""R7: reliance on offsets."""

from __future__ import annotations

from typing import Optional

from .base import Rule, RuleContext, RuleResult


def check(ctx: RuleContext) -> Optional[RuleResult]:
    c = ctx.claim
    if not (c.neutrality or c.claimed_reduction_tco2e is not None):
        return None
    offsets = ctx.graph.offsets(c.org, year=c.period)
    if not offsets:
        return None
    volume = sum(o.volume_tco2e for o in offsets)

    if c.claimed_reduction_tco2e:
        base, basis = c.claimed_reduction_tco2e, "claimed reduction"
    else:
        kpis = [k for k in c.kpis if ctx.category(k) == "emissions"] or ["ghg_scope1", "ghg_scope2"]
        base = sum(o.value for k in kpis for o in ctx.graph.observations(c.org, kpi=k, period=c.period))
        basis = f"gross emissions ({', '.join(kpis)})"
    if base <= 0:
        return None
    share = volume / base
    limit = ctx.cfg["rules"]["R7_max_offset_share"]
    if share <= limit:
        return None
    return RuleResult(
        code="R7",
        name="Offset reliance",
        detail=f"Offsets of {volume:g} tCO2e cover {share:.0%} of the {basis} ({base:g} tCO2e); limit is {limit:.0%}.",
        params={"offset_volume": volume, "basis": basis, "basis_value": base, "share": round(share, 3), "limit": limit},
        evidence_ids=[o.id for o in offsets],
    )


RULE = Rule(
    code="R7",
    name="Offset reliance",
    greenwashing_type="Irrelevance / misleading",
    check=check,
    counterfactual="Report gross emissions reductions separately from offsets, with the offset standard and vintage.",
)
