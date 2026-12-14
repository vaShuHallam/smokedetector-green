"""Graph node models and the in-memory evidence graph.

The node types extend EmeraldGraph (organisations, KPI observations, goals,
claims, documents) with the provenance properties the weightlessness rules
need: source type, dates, scope, boundary and offsets. Names will be aligned
with EmeraldGraph's labels once its schema is mapped (milestone 3).
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Iterable, Optional

import networkx as nx
from pydantic import BaseModel, Field


class SourceType(str, Enum):
    SELF_REPORTED = "self_reported"
    ASSURED = "assured"
    INDEPENDENT = "independent"


class ClaimType(str, Enum):
    KPI = "kpi"
    TARGET = "target"
    CERTIFICATION = "certification"
    COMPARATIVE = "comparative"
    OFFSET = "offset"
    VAGUE = "vague"


class Label(str, Enum):
    SUPPORTED = "supported"
    WEIGHTLESS = "weightless"
    UNVERIFIABLE = "unverifiable"
    CONTRADICTED = "contradicted"


class Stance(str, Enum):
    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"
    NEUTRAL = "neutral"


# --------------------------------------------------------------------------
# Nodes
# --------------------------------------------------------------------------


class Organisation(BaseModel):
    id: str
    name: str
    aliases: list[str] = Field(default_factory=list)


class Document(BaseModel):
    id: str
    org: str
    title: str
    source_type: SourceType
    publisher: str
    published_on: date
    assurance_level: Optional[str] = None  # e.g. "limited", "reasonable"


class KPIObservation(BaseModel):
    id: str
    org: str
    kpi: str
    value: float
    unit: str
    period: int  # reporting year
    boundary: Optional[str] = None  # e.g. "operational control"
    scope: Optional[int] = None  # GHG scope 1/2/3 where relevant
    method: Optional[str] = None  # e.g. "market-based"
    document_id: str
    page: Optional[int] = None


class Milestone(BaseModel):
    year: int
    value: float


class Goal(BaseModel):
    id: str
    org: str
    kpi: str
    target_value: float
    target_year: int
    baseline_value: Optional[float] = None
    baseline_year: Optional[int] = None
    interim_milestones: list[Milestone] = Field(default_factory=list)
    validated_by: Optional[str] = None
    document_id: str
    page: Optional[int] = None


class OffsetPurchase(BaseModel):
    id: str
    org: str
    year: int
    volume_tco2e: float
    standard: Optional[str] = None
    vintage: Optional[int] = None
    document_id: str
    page: Optional[int] = None


class ExternalFinding(BaseModel):
    id: str
    org: str
    issuer: str
    finding_type: str  # ruling, rating, registry, news
    stance: Stance
    date: date
    about_kpis: list[str] = Field(default_factory=list)
    text: str
    document_id: str


class Claim(BaseModel):
    """An atomic claim span extracted from a report.

    Fields after `claim_type` are filled by extraction (LLM in milestone 2,
    hand-written in tests) and are what the rules read.
    """

    id: str
    org: str
    report_id: str
    span: str
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    page: Optional[int] = None
    claim_type: ClaimType
    period: int  # reporting year the claim speaks for
    kpis: list[str] = Field(default_factory=list)
    scopes: list[int] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    claimed_value: Optional[float] = None
    claimed_unit: Optional[str] = None
    claimed_boundary: Optional[str] = None
    claimed_reduction_tco2e: Optional[float] = None  # for reduction/offset claims
    neutrality: bool = False  # "carbon neutral", "net zero" style claims
    material: bool = True


# --------------------------------------------------------------------------
# Graph
# --------------------------------------------------------------------------

NODE_TYPES = {
    "Organisation": Organisation,
    "Document": Document,
    "KPIObservation": KPIObservation,
    "Goal": Goal,
    "OffsetPurchase": OffsetPurchase,
    "ExternalFinding": ExternalFinding,
}


class EvidenceGraph:
    """A small typed property graph backed by networkx.

    Edges follow the design doc: ABOUT_ORG, STATED_IN, HAS_GOAL, MEASURES.
    A Neo4j-backed adapter with the same query methods comes in milestone 3.
    """

    def __init__(self) -> None:
        self.g = nx.MultiDiGraph()

    # ---- building -------------------------------------------------------

    def add(self, node: BaseModel) -> None:
        kind = type(node).__name__
        if kind not in NODE_TYPES:
            raise TypeError(f"Unsupported node type: {kind}")
        self.g.add_node(node.id, kind=kind, model=node)
        org = getattr(node, "org", None)
        if org is not None and kind != "Organisation":
            rel = {"Goal": "HAS_GOAL", "Document": "PUBLISHED"}.get(kind, "HAS")
            self.g.add_edge(org, node.id, rel=rel)
        doc_id = getattr(node, "document_id", None)
        if doc_id is not None:
            self.g.add_edge(node.id, doc_id, rel="STATED_IN")

    def add_all(self, nodes: Iterable[BaseModel]) -> None:
        # Organisations and documents first so edges point at typed nodes.
        order = {"Organisation": 0, "Document": 1}
        for node in sorted(nodes, key=lambda n: order.get(type(n).__name__, 2)):
            self.add(node)

    # ---- queries --------------------------------------------------------

    def _of(self, kind: str) -> list:
        return [d["model"] for _, d in self.g.nodes(data=True) if d.get("kind") == kind]

    def get(self, node_id: str):
        data = self.g.nodes.get(node_id)
        return data.get("model") if data else None

    def document(self, doc_id: str) -> Optional[Document]:
        node = self.get(doc_id)
        return node if isinstance(node, Document) else None

    def observations(
        self,
        org: str,
        kpi: Optional[str] = None,
        period: Optional[int] = None,
        scope: Optional[int] = None,
    ) -> list[KPIObservation]:
        out = []
        for o in self._of("KPIObservation"):
            if o.org != org:
                continue
            if kpi is not None and o.kpi != kpi:
                continue
            if period is not None and o.period != period:
                continue
            if scope is not None and o.scope != scope:
                continue
            out.append(o)
        return out

    def goals(self, org: str, kpi: Optional[str] = None) -> list[Goal]:
        return [
            g for g in self._of("Goal") if g.org == org and (kpi is None or g.kpi == kpi)
        ]

    def offsets(self, org: str, year: Optional[int] = None) -> list[OffsetPurchase]:
        return [
            o for o in self._of("OffsetPurchase") if o.org == org and (year is None or o.year == year)
        ]

    def findings(self, org: str, kpis: Optional[list[str]] = None) -> list[ExternalFinding]:
        out = []
        for f in self._of("ExternalFinding"):
            if f.org != org:
                continue
            if kpis and f.about_kpis and not set(kpis) & set(f.about_kpis):
                continue
            out.append(f)
        return out

    def documents_of(self, org: str) -> list[Document]:
        return [d for d in self._of("Document") if d.org == org]

    def organisation(self, org_id: str) -> Optional[Organisation]:
        node = self.get(org_id)
        return node if isinstance(node, Organisation) else None
