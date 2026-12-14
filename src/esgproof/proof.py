"""Proof objects: one checkable JSON record per claim."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field

from .rules import RULES_BY_CODE, RuleResult
from .schema import Claim, Label


class EvidenceRecord(BaseModel):
    node_id: str
    kind: str
    path: list[str]
    text: str
    document_id: str
    doc_page: Optional[int] = None
    source_type: str
    stance: str
    scores: dict[str, float]


class Proof(BaseModel):
    claim_id: str
    span: str
    char_range: Optional[list[int]] = None
    page: Optional[int] = None
    claim_type: str
    label: Label
    reasons: list[dict[str, Any]] = Field(default_factory=list)
    evidence: list[EvidenceRecord] = Field(default_factory=list)
    weight: float = 0.0
    score_cs: int = 0
    rationale: str = ""
    counterfactual: str = ""
    config_version: str = ""


def template_rationale(label: Label, reasons: list[RuleResult], n_evidence: int) -> str:
    """Deterministic rationale. Milestone 2 replaces this with an LLM-written
    sentence constrained to the reasons and evidence already chosen here."""
    if label == Label.SUPPORTED:
        return f"The claim matches {n_evidence} evidence item(s) and no weightlessness rule applies."
    if label == Label.CONTRADICTED:
        return "Evidence in the graph conflicts with the claim."
    if label == Label.UNVERIFIABLE:
        return "No relevant evidence was found in any evidence store."
    names = ", ".join(r.name.lower() for r in reasons) or "inconclusive evidence"
    return f"The claim carries no evidential weight: {names}."


def counterfactual_for(reasons: list[RuleResult], label: Label) -> str:
    if label == Label.SUPPORTED:
        return ""
    if label == Label.UNVERIFIABLE:
        return RULES_BY_CODE["R0"].counterfactual
    if label == Label.CONTRADICTED:
        return "Correct the figure, or explain the discrepancy with the evidence cited."
    return " ".join(RULES_BY_CODE[r.code].counterfactual for r in reasons)


def build_proof(
    claim: Claim,
    label: Label,
    reasons: list[RuleResult],
    evidence: list[EvidenceRecord],
    weight: float,
    cs: int,
    config_version: str,
) -> Proof:
    char_range = [claim.char_start, claim.char_end] if claim.char_start is not None else None
    return Proof(
        claim_id=claim.id,
        span=claim.span,
        char_range=char_range,
        page=claim.page,
        claim_type=claim.claim_type.value,
        label=label,
        reasons=[r.to_dict() for r in reasons],
        evidence=evidence,
        weight=round(weight, 4),
        score_cs=cs,
        rationale=template_rationale(label, reasons, len(evidence)),
        counterfactual=counterfactual_for(reasons, label),
        config_version=config_version,
    )
