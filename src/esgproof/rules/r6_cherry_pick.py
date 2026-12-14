"""R6: cherry-picked metric."""

from __future__ import annotations

from typing import Optional

from .base import Rule, RuleContext, RuleResult, improved


def _total(ctx: RuleContext, kpi: str, period: int) -> Optional[float]:
    obs = ctx.graph.observations(ctx.claim.org, kpi=kpi, period=period)
    return sum(o.value for o in obs) if obs else None


def check(ctx: RuleContext) -> Optional[RuleResult]:
    c = ctx.claim
    categories = {ctx.category(k) for k in c.kpis} - {None}
    if not categories:
        return None
    worsened = []
    ids: list[str] = []
    for kpi, meta in ctx.kpi_registry.items():
        if kpi in c.kpis or meta.get("category") not in categories:
            continue
        before, after = _total(ctx, kpi, c.period - 1), _total(ctx, kpi, c.period)
        if before is None or after is None:
            continue
        if improved(before, after, meta.get("better")) is False and before != after:
            change = (after - before) / before if before else float("inf")
            worsened.append({"kpi": kpi, "from": before, "to": after, "change": round(change, 3)})
            ids.extend(o.id for p in (c.period - 1, c.period) for o in ctx.graph.observations(c.org, kpi=kpi, period=p))
    if not worsened:
        return None
    parts = [f"{w['kpi']} went from {w['from']:g} to {w['to']:g} ({w['change']:+.0%})" for w in worsened]
    return RuleResult(
        code="R6",
        name="Cherry-picked metric",
        detail=f"A related KPI in the same category worsened in {c.period}: " + "; ".join(parts) + ".",
        params={"worsened": worsened},
        evidence_ids=ids,
    )


RULE = Rule(
    code="R6",
    name="Cherry-picked metric",
    greenwashing_type="Hidden trade-off",
    check=check,
    counterfactual="Report the related KPIs that worsened in the same period next to the favourable one.",
)
