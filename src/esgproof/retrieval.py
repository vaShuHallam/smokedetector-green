"""Evidence retrieval over the graph.

Milestone 1 retrieves by organisation and KPI, which is enough to exercise
the rules. Milestone 3 adds ClaimVer-style multi-hop path search over
EmeraldGraph and passage retrieval from EmeraldDB behind the same interface.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from .schema import (
    Claim,
    EvidenceGraph,
    ExternalFinding,
    Goal,
    KPIObservation,
    OffsetPurchase,
    SourceType,
    Stance,
)


class EvidenceItem(BaseModel):
    node_id: str
    kind: str  # KPIObservation, Goal, OffsetPurchase, ExternalFinding
    path: list[str]  # org -REL-> node -STATED_IN-> document
    text: str  # verbalised form, used for semantic similarity
    entities: list[str] = Field(default_factory=list)
    document_id: str
    page: Optional[int] = None
    source_type: SourceType
    assured: bool = False
    evidence_year: int
    specificity: str  # full | figure_only | qualitative
    stance: Stance = Stance.NEUTRAL


def _source(graph: EvidenceGraph, doc_id: str) -> tuple[SourceType, bool, int]:
    doc = graph.document(doc_id)
    if doc is None:
        return SourceType.SELF_REPORTED, False, 0
    assured = doc.source_type == SourceType.ASSURED or bool(doc.assurance_level)
    return doc.source_type, assured, doc.published_on.year


def _org_names(graph: EvidenceGraph, org_id: str) -> list[str]:
    org = graph.organisation(org_id)
    if org is None:
        return [org_id]
    return [org.name, *org.aliases]


def _observation_item(graph: EvidenceGraph, o: KPIObservation) -> EvidenceItem:
    st, assured, _ = _source(graph, o.document_id)
    has_unit = bool(o.unit)
    full = has_unit and o.boundary is not None
    scope = f" scope {o.scope}" if o.scope else ""
    boundary = f" ({o.boundary})" if o.boundary else ""
    return EvidenceItem(
        node_id=o.id,
        kind="KPIObservation",
        path=[o.org, "HAS", o.id, "STATED_IN", o.document_id],
        text=f"{_org_names(graph, o.org)[0]} {o.kpi.replace('_', ' ')}{scope} {o.period}: {o.value:g} {o.unit}{boundary}",
        entities=[*_org_names(graph, o.org), o.kpi, str(o.period)],
        document_id=o.document_id,
        page=o.page,
        source_type=st,
        assured=assured,
        evidence_year=o.period,
        specificity="full" if full else ("figure_only" if has_unit else "qualitative"),
    )


def _goal_item(graph: EvidenceGraph, g: Goal) -> EvidenceItem:
    st, assured, year = _source(graph, g.document_id)
    full = g.baseline_year is not None and g.baseline_value is not None
    return EvidenceItem(
        node_id=g.id,
        kind="Goal",
        path=[g.org, "HAS_GOAL", g.id, "STATED_IN", g.document_id],
        text=f"{_org_names(graph, g.org)[0]} target {g.kpi.replace('_', ' ')} {g.target_value:g} by {g.target_year}",
        entities=[*_org_names(graph, g.org), g.kpi, str(g.target_year)],
        document_id=g.document_id,
        page=g.page,
        source_type=st,
        assured=assured,
        evidence_year=year,
        specificity="full" if full else "figure_only",
    )


def _offset_item(graph: EvidenceGraph, o: OffsetPurchase) -> EvidenceItem:
    st, assured, _ = _source(graph, o.document_id)
    return EvidenceItem(
        node_id=o.id,
        kind="OffsetPurchase",
        path=[o.org, "HAS", o.id, "STATED_IN", o.document_id],
        text=f"{_org_names(graph, o.org)[0]} offsets purchased {o.year}: {o.volume_tco2e:g} tCO2e",
        entities=[*_org_names(graph, o.org), "offsets", str(o.year)],
        document_id=o.document_id,
        page=o.page,
        source_type=st,
        assured=assured,
        evidence_year=o.year,
        specificity="figure_only",
    )


def _finding_item(graph: EvidenceGraph, f: ExternalFinding) -> EvidenceItem:
    st, assured, _ = _source(graph, f.document_id)
    return EvidenceItem(
        node_id=f.id,
        kind="ExternalFinding",
        path=[f.org, "HAS", f.id, "STATED_IN", f.document_id],
        text=f.text,
        entities=[*_org_names(graph, f.org), *f.about_kpis, f.issuer],
        document_id=f.document_id,
        page=None,
        source_type=st,
        assured=assured,
        evidence_year=f.date.year,
        specificity="qualitative",
        stance=f.stance,
    )


def retrieve(claim: Claim, graph: EvidenceGraph) -> list[EvidenceItem]:
    """Return evidence relevant to a claim: same org and at least one shared KPI.

    Goals, offsets and external findings are included by claim type.
    """
    items: list[EvidenceItem] = []
    for kpi in claim.kpis:
        for o in graph.observations(claim.org, kpi=kpi):
            items.append(_observation_item(graph, o))
        for g in graph.goals(claim.org, kpi=kpi):
            items.append(_goal_item(graph, g))
    if claim.neutrality or claim.claimed_reduction_tco2e is not None or claim.claim_type.value == "offset":
        for o in graph.offsets(claim.org):
            items.append(_offset_item(graph, o))
    for f in graph.findings(claim.org, kpis=claim.kpis or None):
        if claim.kpis or not f.about_kpis:
            items.append(_finding_item(graph, f))
    # De-duplicate by node id, keeping order.
    seen: set[str] = set()
    unique = []
    for it in items:
        if it.node_id not in seen:
            seen.add(it.node_id)
            unique.append(it)
    return unique
