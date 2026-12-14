"""Decide whether each evidence item supports, contradicts or is neutral to a claim.

Deterministic for milestone 1: numeric comparison for KPI claims, the
recorded stance for external findings. An NLI or LLM stance model can be
added in milestone 2 for qualitative evidence, behind `assign_stances`.
"""

from __future__ import annotations

from .retrieval import EvidenceItem
from .schema import Claim, ClaimType, EvidenceGraph, KPIObservation, Stance


def _norm(s):
    return s.strip().lower().replace(" ", "") if s else None


def _kpi_stance(claim: Claim, obs: KPIObservation, tolerance: float) -> Stance:
    if claim.claim_type == ClaimType.TARGET:
        return Stance.NEUTRAL  # a target value is not comparable with a current observation
    if claim.claimed_value is None or obs.kpi not in claim.kpis or obs.period != claim.period:
        return Stance.NEUTRAL
    if claim.claimed_unit and _norm(claim.claimed_unit) != _norm(obs.unit):
        return Stance.NEUTRAL  # not comparable; R8 explains it
    if len(claim.kpis) > 1:
        return Stance.NEUTRAL  # an aggregate claim; compared in `_aggregate_stance`
    denom = abs(obs.value) or 1.0
    return Stance.SUPPORTS if abs(claim.claimed_value - obs.value) / denom <= tolerance else Stance.CONTRADICTS


def _aggregate_stance(claim: Claim, graph: EvidenceGraph, tolerance: float) -> Stance:
    """For claims summing several KPIs (e.g. scope 1 + 2), compare against the sum."""
    if claim.claim_type == ClaimType.TARGET or claim.claimed_value is None or len(claim.kpis) < 2:
        return Stance.NEUTRAL
    obs = [o for k in claim.kpis for o in graph.observations(claim.org, kpi=k, period=claim.period)]
    if not obs or {o.kpi for o in obs} != set(claim.kpis):
        return Stance.NEUTRAL
    total = sum(o.value for o in obs)
    denom = abs(total) or 1.0
    return Stance.SUPPORTS if abs(claim.claimed_value - total) / denom <= tolerance else Stance.CONTRADICTS


def assign_stances(claim: Claim, graph: EvidenceGraph, evidence: list[EvidenceItem], cfg: dict) -> list[EvidenceItem]:
    tol = cfg["matching"]["value_tolerance"]
    agg = _aggregate_stance(claim, graph, tol)
    out = []
    for e in evidence:
        stance = e.stance
        if e.kind == "KPIObservation":
            node = graph.get(e.node_id)
            stance = _kpi_stance(claim, node, tol)
            if stance == Stance.NEUTRAL and agg != Stance.NEUTRAL and node.kpi in claim.kpis and node.period == claim.period:
                stance = agg
        elif e.kind == "Goal" and claim.claim_type == ClaimType.TARGET:
            node = graph.get(e.node_id)
            # The goal record confirms the commitment exists; whether it carries
            # weight is R1's job.
            if claim.claimed_value is None or abs(node.target_value - claim.claimed_value) <= tol * (abs(node.target_value) or 1):
                stance = Stance.SUPPORTS
            else:
                stance = Stance.CONTRADICTS
        out.append(e.model_copy(update={"stance": stance}))
    return out
