"""esgproof: explainable, reason-coded evidence assessment of ESG claims."""

from .config import load_config
from .io import load_claims, load_graph
from .pipeline import ReportAssessment, Verdict, assess, assess_claim
from .schema import Claim, ClaimType, EvidenceGraph, Label

__all__ = [
    "Claim",
    "ClaimType",
    "EvidenceGraph",
    "Label",
    "ReportAssessment",
    "Verdict",
    "assess",
    "assess_claim",
    "load_claims",
    "load_config",
    "load_graph",
]
__version__ = "0.1.0"
