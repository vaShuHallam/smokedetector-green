"""Evidential weight scoring: ClaimVer's TMS extended with I, R and S.

    TMS_e   = alpha * SS_e + beta * EPR_e
    w_e     = TMS_e * I_e * R_e * S_e
    W_i     = max_e w_e
    ESG-KAS = sigma( (1/n) * sum_i W_i * cs(y_i) ),
              sigma(x) = 1 / (1 + exp(-gamma x)), gamma = 3 if x < 0 else 1
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Callable, Optional

from .retrieval import EvidenceItem
from .schema import Claim, Label, SourceType

Similarity = Callable[[str, str], float]

_TOKEN = re.compile(r"[a-z0-9]+")


def bow_cosine(a: str, b: str) -> float:
    """Bag-of-words cosine. A dependency-free stand-in for embedding similarity;
    swap for a sentence-embedding model via `similarity=` in `assess`."""
    ta, tb = Counter(_TOKEN.findall(a.lower())), Counter(_TOKEN.findall(b.lower()))
    if not ta or not tb:
        return 0.0
    dot = sum(ta[t] * tb[t] for t in ta)
    return dot / (math.sqrt(sum(v * v for v in ta.values())) * math.sqrt(sum(v * v for v in tb.values())))


def entity_presence_ratio(claim: Claim, item: EvidenceItem) -> float:
    entities = claim.entities or [claim.org, *claim.kpis]
    if not entities:
        return 0.0
    haystack = " ".join([item.text, *item.entities]).lower()
    hits = sum(1 for ent in entities if ent.lower() in haystack)
    return hits / len(entities)


def independence(item: EvidenceItem, cfg: dict) -> float:
    table = cfg["scoring"]["independence"]
    if item.source_type == SourceType.INDEPENDENT:
        return table["independent"]
    if item.source_type == SourceType.ASSURED or item.assured:
        return table["assured"]
    return table["self_reported"]


def recency(item: EvidenceItem, claim: Claim, cfg: dict) -> float:
    age = max(0, claim.period - item.evidence_year)
    return math.exp(-cfg["scoring"]["recency_lambda"] * age)


def specificity(item: EvidenceItem, cfg: dict) -> float:
    return cfg["scoring"]["specificity"][item.specificity]


def score_item(claim: Claim, item: EvidenceItem, cfg: dict, similarity: Optional[Similarity] = None) -> dict:
    sim = similarity or bow_cosine
    ss = sim(claim.span, item.text)
    epr = entity_presence_ratio(claim, item)
    tms = cfg["scoring"]["alpha"] * ss + cfg["scoring"]["beta"] * epr
    i, r, s = independence(item, cfg), recency(item, claim, cfg), specificity(item, cfg)
    return {
        "ss": round(ss, 4),
        "epr": round(epr, 4),
        "tms": round(tms, 4),
        "I": i,
        "R": round(r, 4),
        "S": s,
        "w": round(tms * i * r * s, 4),
    }


def claim_score(label: Label, has_relevant_evidence: bool, cfg: dict) -> int:
    cs = cfg["scoring"]["claim_scores"]
    if label == Label.SUPPORTED:
        return cs["supported"]
    if label == Label.CONTRADICTED:
        return cs["contradicted"]
    if label == Label.WEIGHTLESS:
        return cs["weightless_with_evidence"] if has_relevant_evidence else cs["weightless_no_evidence"]
    return cs["unverifiable"]


def modified_sigmoid(x: float, cfg: dict) -> float:
    gamma = cfg["scoring"]["gamma_negative"] if x < 0 else cfg["scoring"]["gamma_positive"]
    return 1.0 / (1.0 + math.exp(-gamma * x))


def esg_kas(weighted_scores: list[float], cfg: dict) -> float:
    """weighted_scores: W_i * cs(y_i) for each claim."""
    if not weighted_scores:
        return modified_sigmoid(0.0, cfg)
    return modified_sigmoid(sum(weighted_scores) / len(weighted_scores), cfg)
