"""R2: self-attested only."""

from __future__ import annotations

from typing import Optional

from ..schema import SourceType, Stance
from .base import Rule, RuleContext, RuleResult


def check(ctx: RuleContext) -> Optional[RuleResult]:
    support = [e for e in ctx.evidence if e.stance != Stance.CONTRADICTS]
    if not support:
        return None
    if any(e.source_type != SourceType.SELF_REPORTED or e.assured for e in support):
        return None
    docs = sorted({e.document_id for e in support})
    return RuleResult(
        code="R2",
        name="Self-attested only",
        detail=f"Every supporting path ends at the company's own unassured documents ({', '.join(docs)}).",
        params={"documents": docs},
        evidence_ids=[e.node_id for e in support],
    )


RULE = Rule(
    code="R2",
    name="Self-attested only",
    greenwashing_type="No proof",
    check=check,
    counterfactual="Obtain third-party assurance for the figure, or cite an independent source that confirms it.",
)
