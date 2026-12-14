"""Load graphs and claims from JSON."""

from __future__ import annotations

import json
from pathlib import Path

from .schema import NODE_TYPES, Claim, EvidenceGraph

_SECTIONS = {
    "organisations": "Organisation",
    "documents": "Document",
    "observations": "KPIObservation",
    "goals": "Goal",
    "offsets": "OffsetPurchase",
    "findings": "ExternalFinding",
}


def load_graph(path: str | Path) -> EvidenceGraph:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    graph = EvidenceGraph()
    nodes = []
    for section, kind in _SECTIONS.items():
        model = NODE_TYPES[kind]
        nodes.extend(model.model_validate(item) for item in data.get(section, []))
    graph.add_all(nodes)
    return graph


def load_claims(path: str | Path) -> list[Claim]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Claim.model_validate(c) for c in data["claims"]]
