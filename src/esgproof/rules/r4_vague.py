"""R4: no measurable referent (vague language)."""

from __future__ import annotations

import re
from typing import Optional

from .base import Rule, RuleContext, RuleResult


def vague_terms_in(text: str, lexicon: list[str]) -> list[str]:
    found = []
    for term in lexicon:
        if re.search(rf"(?<![\w-]){re.escape(term)}(?![\w-])", text, flags=re.IGNORECASE):
            found.append(term)
    return found


def check(ctx: RuleContext) -> Optional[RuleResult]:
    c = ctx.claim
    terms = vague_terms_in(c.span, ctx.cfg["rules"].get("vague_terms", []))
    if not terms:
        return None
    measurable = [e for e in ctx.evidence if e.kind in ("KPIObservation", "Goal")]
    if measurable or c.claimed_value is not None:
        return None
    return RuleResult(
        code="R4",
        name="No measurable referent",
        detail=f"Vague term(s) {', '.join(repr(t) for t in terms)} link to no KPI observation or goal.",
        params={"terms": terms},
    )


RULE = Rule(
    code="R4",
    name="No measurable referent",
    greenwashing_type="Vagueness",
    check=check,
    counterfactual="Replace the vague wording with a specific, measured outcome (KPI, value, unit, period).",
)
