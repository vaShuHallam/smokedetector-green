"""R3: scope omission in emissions claims."""

from __future__ import annotations

import re
from typing import Optional

from .base import Rule, RuleContext, RuleResult

_SCOPE_KPI = re.compile(r"scope(\d+)")
_NAMES_SCOPE = re.compile(r"scope\s*[123]", re.IGNORECASE)


def _cited_scopes(ctx: RuleContext) -> set[int]:
    scopes = set(ctx.claim.scopes)
    for kpi in ctx.claim.kpis:
        m = _SCOPE_KPI.search(kpi)
        if m:
            scopes.update(int(d) for d in m.group(1))  # "12" -> {1, 2}
    return scopes


def check(ctx: RuleContext) -> Optional[RuleResult]:
    c = ctx.claim
    if not any(ctx.category(k) == "emissions" for k in c.kpis):
        return None
    cited = _cited_scopes(ctx)
    if not cited or 3 in cited:
        return None
    # A claim that names its scopes ("Scope 1 emissions were ...") is not an
    # omission; one that presents partial scopes as "our emissions" is.
    if _NAMES_SCOPE.search(c.span) and not c.neutrality:
        return None

    scope3 = ctx.graph.observations(c.org, kpi="ghg_scope3", period=c.period)
    if not scope3:
        return None
    s3 = sum(o.value for o in scope3)
    claim_scope_kpis = [k for k in c.kpis if k.startswith("ghg_scope") and k != "ghg_scope3"]
    cited_obs = [o for k in claim_scope_kpis for o in ctx.graph.observations(c.org, kpi=k, period=c.period)]
    if not cited_obs:
        cited_obs = [o for s in sorted(cited) for o in ctx.graph.observations(c.org, kpi=f"ghg_scope{s}", period=c.period)]
    cited_total = sum(o.value for o in cited_obs)
    if s3 <= cited_total:
        return None
    share = s3 / (s3 + cited_total)
    return RuleResult(
        code="R3",
        name="Scope omission",
        detail=(
            f"The claim covers scope {', '.join(map(str, sorted(cited)))} only ({cited_total:g} tCO2e), "
            f"but scope 3 is {s3:g} tCO2e in {c.period}, {share:.0%} of the reported total."
        ),
        params={"cited_scopes": sorted(cited), "cited_total": cited_total, "scope3": s3, "scope3_share": round(share, 3)},
        evidence_ids=[o.id for o in scope3 + cited_obs],
    )


RULE = Rule(
    code="R3",
    name="Scope omission",
    greenwashing_type="Hidden trade-off",
    check=check,
    counterfactual="State scope 3 emissions alongside the claim, or limit the claim's wording to the scopes it covers.",
)
