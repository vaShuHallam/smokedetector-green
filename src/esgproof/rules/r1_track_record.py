"""R1: commitment without track record."""

from __future__ import annotations

from typing import Optional

from ..schema import ClaimType
from .base import Rule, RuleContext, RuleResult, meets


def check(ctx: RuleContext) -> Optional[RuleResult]:
    c = ctx.claim
    if c.claim_type != ClaimType.TARGET:
        return None

    lenient = ctx.cfg["rules"].get("R1_mode", "strict") == "lenient"
    goals = [g for kpi in c.kpis for g in ctx.graph.goals(c.org, kpi=kpi)]
    if not goals and lenient:
        return None  # lenient: only a missed milestone counts, not missing records
    if not goals:
        # Only meaningful if the company's own reporting is in the graph;
        # otherwise the absence is missing data, not a missing commitment.
        if not ctx.graph.documents_of(c.org):
            return None
        return RuleResult(
            code="R1",
            name="Commitment without track record",
            detail=f"No Goal is recorded for {', '.join(c.kpis) or 'the claimed KPI'}; the commitment exists only as text.",
            params={"kpis": c.kpis},
        )

    problems: list[str] = []
    ids: list[str] = []
    for g in goals:
        ids.append(g.id)
        since = g.baseline_year if g.baseline_year is not None else -1
        progress = [o for o in ctx.graph.observations(c.org, kpi=g.kpi) if o.period > since]
        if not lenient:
            if g.baseline_year is None or g.baseline_value is None:
                problems.append(f"{g.id} has no baseline")
            if not g.interim_milestones:
                problems.append(f"{g.id} has no interim milestones")
            if not progress:
                problems.append(f"{g.id} has no observations of {g.kpi} after its baseline")
        ids.extend(o.id for o in progress)
        better = ctx.better(g.kpi)
        for m in g.interim_milestones:
            if m.year > c.period:
                continue
            obs = ctx.graph.observations(c.org, kpi=g.kpi, period=m.year)
            if not obs:
                problems.append(f"milestone {m.year} ({m.value:g}) has no matching observation")
                continue
            value = sum(o.value for o in obs)
            if meets(value, m.value, better) is False:
                problems.append(f"milestone {m.year} missed: observed {value:g} vs target {m.value:g}")

    if not problems:
        return None
    return RuleResult(
        code="R1",
        name="Commitment without track record",
        detail="; ".join(problems),
        params={"goals": [g.id for g in goals]},
        evidence_ids=ids,
    )


RULE = Rule(
    code="R1",
    name="Commitment without track record",
    greenwashing_type="No proof",
    check=check,
    counterfactual="Disclose a baseline year and value, interim milestones, and yearly progress figures for the target KPI.",
)
