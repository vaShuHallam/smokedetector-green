import pytest

from esgproof import Claim, ClaimType, EvidenceGraph, Label, assess_claim, load_config
from esgproof.extract import MockClient
from esgproof.text_evidence import StanceJudge, TextIndex, TextPassage, chunk_page, load_emeraldmind_text

PAGES = [
    ("Starbucks partnered with Volvo Cars to install electric vehicle chargers at up to 15 stores "
     "along a 1,350-mile route from Colorado to Seattle.", 12),
    ("Our coffee is ethically sourced. We work with farmers across 30 countries.", 4),
    ("We reduced packaging waste at our roasting plants. Cups remain hard to recycle in most cities.", 20),
]


def _index():
    return TextIndex([TextPassage(id=f"sb:p{pg}", org="starbucks", document_id="starbucks_2022", year=2022,
                                  page=pg, text=t) for t, pg in PAGES])


def _claim(span, ctype=ClaimType.VAGUE):
    return Claim(id="c", org="starbucks", report_id="r", span=span, claim_type=ctype, period=2022)


def test_chunk_page_keeps_sentences_and_size():
    text = " ".join(f"Sentence number {i} about emissions." for i in range(100))
    chunks = chunk_page(text, max_chars=200)
    assert all(len(c) <= 200 for c in chunks) and all(c.endswith(".") for c in chunks)


def test_bm25_ranks_relevant_passage_first():
    hits = _index().search("starbucks", "Starbucks and Volvo install EV chargers along a route to Seattle", k=2)
    assert hits[0].page == 12
    assert _index().search("amazon", "chargers") == []  # other companies' text is never searched


def test_judge_keeps_verified_quotes_and_drops_neutral():
    def responder(system, user):
        return {"judgements": [
            {"passage": 1, "stance": "supports", "quote": "Starbucks partnered with Volvo Cars to install electric vehicle chargers"},
            {"passage": 2, "stance": "neutral", "quote": ""},
            {"passage": 3, "stance": "contradicts", "quote": "This sentence is not in the passage."},
        ]}

    judge = StanceJudge(MockClient(responder))
    out = judge.judge(_claim("x"), [p for p in _index().passages])
    assert len(out) == 1 and out[0][0].page == 12
    assert judge.dropped_quotes == 1  # invented quote rejected


def test_qualitative_claim_can_now_be_supported():
    def responder(system, user):
        return {"judgements": [{"passage": 1, "stance": "supports",
                                "quote": "Starbucks partnered with Volvo Cars to install electric vehicle chargers at up to 15 stores"}]}

    cfg = load_config()
    claim = _claim("Starbucks, in partnership with Volvo, is installing EV chargers along a route to Seattle.", ClaimType.KPI)
    proof = assess_claim(claim, EvidenceGraph(), cfg, text=(_index(), StanceJudge(MockClient(responder))))
    assert proof.label == Label.SUPPORTED
    ev = proof.evidence[0]
    assert ev.kind == "Passage" and ev.doc_page == 12 and ev.stance == "supports"


def test_r2_only_for_claims_needing_outside_validation():
    def responder(system, user):
        return {"judgements": [{"passage": 1, "stance": "supports", "quote": "Starbucks partnered with Volvo Cars"}]}

    cfg = load_config()
    text = (_index(), StanceJudge(MockClient(responder)))
    kpi = assess_claim(_claim("Starbucks partnered with Volvo on EV chargers", ClaimType.KPI), EvidenceGraph(), cfg, text=text)
    comp = assess_claim(_claim("Starbucks leads the industry with Volvo EV chargers", ClaimType.COMPARATIVE), EvidenceGraph(), cfg, text=text)
    assert kpi.label == Label.SUPPORTED
    assert comp.label == Label.WEIGHTLESS and [r["code"] for r in comp.reasons] == ["R2"]


def test_load_emeraldmind_text(tmp_path):
    d = tmp_path / "text" / "lufthansa_2023_text"
    d.mkdir(parents=True)
    (d / "lufthansa_2023_page_7.txt").write_text("Lufthansa Group uses sustainable aviation fuel on selected routes. " * 3)
    idx = load_emeraldmind_text(tmp_path / "text")
    assert idx.orgs() == ["lufthansa-group"]  # folder name mapped to the EmeraldData org id
    assert idx.passages[0].page == 7 and idx.passages[0].year == 2023


def test_passage_contradictions_can_be_switched_off():
    def responder(system, user):
        return {"judgements": [{"passage": 1, "stance": "contradicts", "quote": "Starbucks partnered with Volvo Cars"}]}

    on = StanceJudge(MockClient(responder)).judge(_claim("x"), _index().passages[:1])
    off = StanceJudge(MockClient(responder), allow_contradicts=False).judge(_claim("x"), _index().passages[:1])
    assert len(on) == 1 and off == []
