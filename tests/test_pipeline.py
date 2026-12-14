import json

from esgproof import Verdict, assess, load_config


def test_sample_report_verdict(claims, graph, cfg):
    result = assess(claims, graph, cfg)
    assert result.n_claims == 12
    assert result.label_counts == {"supported": 2, "weightless": 7, "unverifiable": 1, "contradicted": 2}
    assert result.coverage == round(10 / 12, 4)
    # Two material claims are contradicted, so the report is flagged.
    assert result.verdict == Verdict.GREENWASHING_RISK
    assert "c09" in result.verdict_reason and "c10" in result.verdict_reason


def test_abstains_when_coverage_is_low(claims, graph):
    cfg = load_config(overrides={"verdict": {"min_coverage": 0.95}})
    assert assess(claims, graph, cfg).verdict == Verdict.ABSTAIN


def test_proofs_are_json_and_carry_provenance(claims, graph, cfg):
    result = assess(claims, graph, cfg)
    payload = json.loads(result.model_dump_json())
    proof = next(p for p in payload["proofs"] if p["claim_id"] == "c02")
    assert proof["label"] == "weightless"
    assert proof["config_version"] == cfg["config_version"]
    ev = proof["evidence"][0]
    assert ev["path"][-1] == ev["document_id"]
    assert ev["source_type"] == "self_reported"
    assert proof["counterfactual"]
