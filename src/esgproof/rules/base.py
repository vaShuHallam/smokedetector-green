"""Shared types for weightlessness rules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from ..retrieval import EvidenceItem
from ..schema import Claim, EvidenceGraph


@dataclass
class RuleContext:
    claim: Claim
    graph: EvidenceGraph
    evidence: list[EvidenceItem]
    cfg: dict[str, Any]

    @property
    def kpi_registry(self) -> dict[str, dict]:
        return self.cfg.get("kpis", {})

    def better(self, kpi: str) -> Optional[str]:
        return self.kpi_registry.get(kpi, {}).get("better")

    def category(self, kpi: str) -> Optional[str]:
        return self.kpi_registry.get(kpi, {}).get("category")


@dataclass
class RuleResult:
    code: str
    name: str
    detail: str
    params: dict[str, Any] = field(default_factory=dict)
    evidence_ids: list[str] = field(default_factory=list)
    greenwashing_type: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "name": self.name,
            "detail": self.detail,
            "params": self.params,
            "evidence_ids": self.evidence_ids,
            "greenwashing_type": self.greenwashing_type,
        }


@dataclass(frozen=True)
class Rule:
    code: str
    name: str
    greenwashing_type: str
    check: Callable[[RuleContext], Optional[RuleResult]]
    counterfactual: str


def improved(before: float, after: float, better: Optional[str]) -> Optional[bool]:
    """True if `after` is an improvement on `before` given the KPI direction."""
    if better == "lower":
        return after < before
    if better == "higher":
        return after > before
    return None


def meets(observed: float, target: float, better: Optional[str]) -> Optional[bool]:
    if better == "lower":
        return observed <= target
    if better == "higher":
        return observed >= target
    return None
