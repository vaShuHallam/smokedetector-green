import pytest

from esgproof import Claim, ClaimType, Label, assess_claim, load_config
from esgproof.schema import Goal, KPIObservation, Milestone

CLAIM_IDS = [f"c{i:02d}" for i in range(1, 13)]


@pytest.mark.parametrize("claim_id", CLAIM_IDS)
def test_sample_claim_gets_expected_label_and_reasons(claim_id, claims, graph, cfg, expected):
    claim = next(c for c in claims if c.id == claim_id)
    proof = assess_claim(claim, graph, cfg)
    exp_label, exp_reasons = expected[claim_id]
    assert proof.label.value == exp_label, proof.model_dump_json(indent=2)
    assert sorted(r["code"] for r in proof.reasons) == sorted(exp_reasons)


def test_every_weightless_claim_has_a_reason(claims, graph, cfg):
    for c in claims:
        proof = assess_claim(c, graph, cfg)
        if proof.label == Label.WEIGHTLESS:
            assert proof.reasons, c.id
            assert proof.counterfactual, c.id


def _claim(**kw):
    base = dict(id="t1", org="acme", report_id="t", span="x", claim_type=ClaimType.KPI, period=2025)
    base.update(kw)
    return Claim(**base)


def test_r3_silent_when_claim_names_its_scope(graph, cfg):
    c = _claim(span="Scope 1 emissions were 12,000 tCO2e.", kpis=["ghg_scope1"], claimed_value=12000, claimed_unit="tCO2e")
    proof = assess_claim(c, graph, cfg)
    assert "R3" not in [r["code"] for r in proof.reasons]


def test_r7_respects_threshold(graph):
    claim = _claim(span="Our deliveries are carbon neutral.", claim_type=ClaimType.OFFSET, neutrality=True)
    loose = load_config(overrides={"rules": {"R7_max_offset_share": 0.9}})
    strict = load_config(overrides={"rules": {"R7_max_offset_share": 0.5}})
    assert "R7" not in [r["code"] for r in assess_claim(claim, graph, loose).reasons]
    proof = assess_claim(claim, graph, strict)
    r7 = next(r for r in proof.reasons if r["code"] == "R7")
    assert r7["params"]["share"] == pytest.approx(0.75)
    assert r7["params"]["limit"] == 0.5  # thresholds are reported in the proof


def test_r5_threshold_configurable(graph):
    claim = _claim(span="Water withdrawal was 1.2 million m3.", kpis=["water_withdrawal"], claimed_value=1_200_000, claimed_unit="m3")
    lenient = load_config(overrides={"rules": {"R5_max_age_years": 5}})
    assert "R5" not in [r["code"] for r in assess_claim(claim, graph, lenient).reasons]


def test_r1_flags_missed_milestone(graph, cfg):
    graph.add(Goal(
        id="goal_s2_tight", org="acme", kpi="ghg_scope2", target_value=2000, target_year=2030,
        baseline_value=9000, baseline_year=2020, interim_milestones=[Milestone(year=2025, value=6000)],
        document_id="doc_kpi_2025",
    ))
    c = _claim(span="We will cut scope 2 emissions to 2,000 tCO2e by 2030.", claim_type=ClaimType.TARGET,
               kpis=["ghg_scope2"], claimed_value=2000)
    proof = assess_claim(c, graph, cfg)
    r1 = next(r for r in proof.reasons if r["code"] == "R1")
    assert "milestone 2025 missed" in r1["detail"]


def test_r8_unit_mismatch(graph, cfg):
    c = _claim(span="Waste was 5,000 kg.", kpis=["waste_total"], claimed_value=5000, claimed_unit="kg")
    proof = assess_claim(c, graph, cfg)
    assert proof.label == Label.WEIGHTLESS
    assert "R8" in [r["code"] for r in proof.reasons]


def test_r0_fallback_for_inconclusive_evidence(graph, cfg):
    graph.add(KPIObservation(id="obs_wr_2025", org="acme", kpi="waste_recycled_share", value=55, unit="%",
                             period=2025, document_id="doc_kpi_2025"))
    c = _claim(span="We are improving how we handle waste.", kpis=["waste_recycled_share"])
    proof = assess_claim(c, graph, cfg)
    assert proof.label == Label.WEIGHTLESS
    assert [r["code"] for r in proof.reasons] == ["R0"]


def test_r5_ignores_targets_and_r1_lenient(graph):
    c = _claim(span="We will reach net zero by 2040.", claim_type=ClaimType.TARGET, kpis=["ghg_total"], claimed_value=0)
    strict = assess_claim(c, graph, load_config())
    lenient = assess_claim(c, graph, load_config(overrides={"rules": {"R1_mode": "lenient"}}))
    assert "R5" not in [r["code"] for r in strict.reasons]
    assert "R1" in [r["code"] for r in strict.reasons]
    assert "R1" not in [r["code"] for r in lenient.reasons]  # no missed milestone, only missing records
