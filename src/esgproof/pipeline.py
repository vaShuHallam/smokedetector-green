"""End-to-end assessment: claims + graph -> proofs + report verdict."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel

from .config import load_config
from .proof import EvidenceRecord, Proof, build_proof
from .retrieval import retrieve
from .rules import RuleContext, RuleResult, run_rules
from .schema import Claim, EvidenceGraph, Label, Stance
from .scoring import Similarity, claim_score, esg_kas, score_item
from .verify import assign_stances


class Verdict(str, Enum):
    GREENWASHING_RISK = "greenwashing_risk"
    MIXED = "mixed"
    LOW_RISK = "low_risk"
    ABSTAIN = "abstain"


class ReportAssessment(BaseModel):
    report_id: Optional[str]
    n_claims: int
    coverage: float
    esg_kas: float
    verdict: Verdict
    verdict_reason: str
    label_counts: dict[str, int]
    proofs: list[Proof]
    config_version: str


def label_claim(evidence, reasons: list[RuleResult]) -> tuple[Label, list[RuleResult]]:
    """Order: contradiction, then weightlessness reasons, then support.

    Relevant but inconclusive evidence with no rule fired gets reason R0,
    so every Weightless label carries at least one reason code.
    """
    if any(e.stance == Stance.CONTRADICTS for e in evidence):
        return Label.CONTRADICTED, reasons
    if reasons:
        return Label.WEIGHTLESS, reasons
    if any(e.stance == Stance.SUPPORTS for e in evidence):
        return Label.SUPPORTED, reasons
    if evidence:
        r0 = RuleResult(
            code="R0",
            name="Inconclusive evidence",
            detail="Relevant evidence exists but none of it confirms or refutes the claim.",
            evidence_ids=[e.node_id for e in evidence],
            greenwashing_type="No proof",
        )
        return Label.WEIGHTLESS, [r0]
    return Label.UNVERIFIABLE, reasons


def assess_claim(claim: Claim, graph: EvidenceGraph, cfg: dict, similarity: Optional[Similarity] = None,
                 text=None) -> Proof:
    """`text` = (TextIndex, StanceJudge) to add judged report passages as evidence."""
    evidence = assign_stances(claim, graph, retrieve(claim, graph), cfg)
    if text is not None:
        from .text_evidence import passage_evidence

        index, judge = text
        k = cfg.get("text", {}).get("k", 3)
        evidence += passage_evidence(claim, judge.judge(claim, index.search(claim.org, claim.span, k=k)))
    reasons = run_rules(RuleContext(claim=claim, graph=graph, evidence=evidence, cfg=cfg))
    label, reasons = label_claim(evidence, reasons)

    records = []
    for e in evidence:
        records.append(
            EvidenceRecord(
                node_id=e.node_id,
                kind=e.kind,
                path=e.path,
                text=e.text,
                document_id=e.document_id,
                doc_page=e.page,
                source_type=e.source_type.value,
                stance=e.stance.value,
                scores=score_item(claim, e, cfg, similarity),
            )
        )
    # The weight is taken from the evidence that drives the label.
    if label == Label.CONTRADICTED:
        pool = [r for r in records if r.stance == Stance.CONTRADICTS.value]
    else:
        pool = [r for r in records if r.stance != Stance.CONTRADICTS.value]
    weight = max((r.scores["w"] for r in pool), default=0.0)
    cs = claim_score(label, bool(evidence), cfg)
    return build_proof(claim, label, reasons, records, weight, cs, cfg["config_version"])


def assess(
    claims: list[Claim],
    graph: EvidenceGraph,
    cfg: Optional[dict] = None,
    similarity: Optional[Similarity] = None,
    text=None,
) -> ReportAssessment:
    cfg = cfg or load_config()
    proofs = [assess_claim(c, graph, cfg, similarity, text) for c in claims]
    n = len(proofs)
    covered = sum(1 for p in proofs if p.evidence)
    coverage = covered / n if n else 0.0
    kas = esg_kas([p.weight * p.score_cs for p in proofs], cfg)

    counts = {label.value: 0 for label in Label}
    for p in proofs:
        counts[p.label.value] += 1

    v = cfg["verdict"]
    material = {c.id for c in claims if c.material}
    contradicted_material = [p.claim_id for p in proofs if p.label == Label.CONTRADICTED and p.claim_id in material]
    if coverage < v["min_coverage"]:
        verdict, why = Verdict.ABSTAIN, f"Only {coverage:.0%} of claims have relevant evidence (minimum {v['min_coverage']:.0%})."
    elif contradicted_material:
        verdict, why = Verdict.GREENWASHING_RISK, f"Material claim(s) contradicted by evidence: {', '.join(contradicted_material)}."
    elif kas < v["risk_below"]:
        verdict, why = Verdict.GREENWASHING_RISK, f"ESG-KAS {kas:.2f} is below {v['risk_below']}."
    elif kas > v["low_risk_above"]:
        verdict, why = Verdict.LOW_RISK, f"ESG-KAS {kas:.2f} is above {v['low_risk_above']}."
    else:
        verdict, why = Verdict.MIXED, f"ESG-KAS {kas:.2f} is between {v['risk_below']} and {v['low_risk_above']}."

    return ReportAssessment(
        report_id=claims[0].report_id if claims else None,
        n_claims=n,
        coverage=round(coverage, 4),
        esg_kas=round(kas, 4),
        verdict=verdict,
        verdict_reason=why,
        label_counts=counts,
        proofs=proofs,
        config_version=cfg["config_version"],
    )
