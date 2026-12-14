import math

import pytest

from esgproof import Label
from esgproof.scoring import bow_cosine, claim_score, esg_kas, modified_sigmoid


def test_bow_cosine_bounds():
    assert bow_cosine("scope 1 emissions", "scope 1 emissions") == pytest.approx(1.0)
    assert bow_cosine("water", "energy") == 0.0
    assert bow_cosine("", "anything") == 0.0


def test_sigmoid_is_asymmetric(cfg):
    assert modified_sigmoid(0, cfg) == pytest.approx(0.5)
    # gamma 3 below zero, 1 above: a negative sum moves further from 0.5
    assert 0.5 - modified_sigmoid(-0.5, cfg) > modified_sigmoid(0.5, cfg) - 0.5
    assert modified_sigmoid(-0.5, cfg) == pytest.approx(1 / (1 + math.exp(1.5)))


def test_kas_is_length_normalised(cfg):
    assert esg_kas([1.0], cfg) == pytest.approx(esg_kas([1.0] * 10, cfg))
    assert esg_kas([], cfg) == pytest.approx(0.5)


@pytest.mark.parametrize(
    "label,has_ev,score",
    [
        (Label.SUPPORTED, True, 2),
        (Label.WEIGHTLESS, True, 1),
        (Label.WEIGHTLESS, False, 0),
        (Label.UNVERIFIABLE, False, 0),
        (Label.CONTRADICTED, True, -1),
    ],
)
def test_claim_scores_follow_claimver(label, has_ev, score, cfg):
    assert claim_score(label, has_ev, cfg) == score


def test_weight_is_product_of_factors(claims, graph, cfg):
    from esgproof import assess_claim

    proof = assess_claim(next(c for c in claims if c.id == "c01"), graph, cfg)
    for ev in proof.evidence:
        s = ev.scores
        assert s["w"] == pytest.approx(s["tms"] * s["I"] * s["R"] * s["S"], abs=1e-3)
        assert 0.0 <= s["w"] <= 1.0


def test_independent_evidence_outweighs_self_reported(cfg):
    ind = cfg["scoring"]["independence"]
    assert ind["independent"] > ind["assured"] > ind["self_reported"]
