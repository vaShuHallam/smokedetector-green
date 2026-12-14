from pathlib import Path

import pytest

from esgproof import ClaimType, assess, load_graph
from esgproof.extract import (
    HeuristicExtractor,
    LLMExtractor,
    MockClient,
    extract_claims,
    parse_json_reply,
    parse_pdf,
    parse_text,
)

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"


@pytest.fixture
def report():
    return parse_text((SAMPLES / "acme_report_2025.txt").read_text(), report_id="acme-2025")


def test_passage_offsets_point_at_report_text(report):
    assert report.passages
    for p in report.passages:
        assert report.text[p.char_start : p.char_end] == p.text
        assert report.page_of(p.char_start) == p.page


def test_form_feed_makes_pages():
    rep = parse_text("Page one about emissions.\fPage two about water.", report_id="r")
    assert [p.page for p in rep.passages] == [1, 2]


def test_parse_pdf_roundtrip(tmp_path):
    from reportlab.pdfgen import canvas

    pdf = tmp_path / "mini.pdf"
    c = canvas.Canvas(str(pdf))
    c.drawString(72, 720, "Scope 1 emissions were 12,000 tCO2e in 2025.")
    c.showPage()
    c.drawString(72, 720, "Water withdrawal was 1.2 million m3.")
    c.save()
    rep = parse_pdf(pdf)
    assert rep.report_id == "mini"
    assert [p.page for p in rep.passages] == [1, 2]
    assert "12,000 tCO2e" in rep.passages[0].text


def test_parse_json_reply_tolerates_fences_and_prose():
    assert parse_json_reply('```json\n{"claims": []}\n```') == {"claims": []}
    assert parse_json_reply('Here you go: {"claims": [1]} hope that helps') == {"claims": [1]}
    with pytest.raises(ValueError):
        parse_json_reply("no json here")


def test_llm_extractor_validates_spans_types_and_kpis(report, cfg):
    def responder(system, user):
        if "Scope 1 emissions were" not in user:
            return {"claims": []}
        return {"claims": [
            {"span": "Scope 1 emissions were 12,000 tCO2e in 2025", "claim_type": "kpi",
             "kpis": ["ghg_scope1", "made_up_kpi"], "scopes": [1], "claimed_value": 12000, "claimed_unit": "tCO2e"},
            {"span": "Scope one emissions came to twelve thousand tonnes", "claim_type": "kpi"},  # paraphrase
            {"span": "We will reach net zero across our operations by 2040.", "claim_type": "pledge"},  # bad type
            {"span": "we will reach NET ZERO across our operations by 2040.", "claim_type": "target", "kpis": ["ghg_total"]},
        ]}

    client = MockClient(responder)
    res = extract_claims(report, LLMExtractor(client), cfg, org="acme", period=2025, org_name="ACME Industries")
    assert len(res.claims) == 2
    kpi, target = res.claims
    assert kpi.kpis == ["ghg_scope1"]  # unknown KPI filtered
    assert target.claim_type == ClaimType.TARGET
    assert target.span == "We will reach net zero across our operations by 2040."  # report's own text, not the model's casing
    for c in res.claims:
        assert report.text[c.char_start : c.char_end] == c.span
    reasons = sorted(d.reason for d in res.dropped)
    assert reasons == ["span not found verbatim in passage", "unknown claim_type 'pledge'"]
    # The system prompt and KPI list reach the model.
    assert "verbatim" in client.calls[0][0] and "ghg_scope1" in client.calls[0][1]


def test_prefilter_skips_non_environmental_passages(report, cfg):
    calls = []
    client = MockClient(lambda s, u: calls.append(u) or {"claims": []})
    extract_claims(report, LLMExtractor(client), cfg, org="acme", period=2025)
    assert calls and not any("approved by the Board" in u for u in calls)


def test_heuristic_extractor_on_sample_report(report, cfg):
    ext = HeuristicExtractor(vague_terms=cfg["rules"]["vague_terms"])
    res = extract_claims(report, ext, cfg, org="acme", period=2025, org_name="ACME Industries")
    by_span = {c.span: c for c in res.claims}

    s1 = next(c for s, c in by_span.items() if s.startswith("Scope 1 emissions were"))
    assert s1.claim_type == ClaimType.KPI and s1.kpis == ["ghg_scope1"]
    assert s1.claimed_value == 12000 and s1.claimed_unit == "tCO2e"

    nz = next(c for s, c in by_span.items() if "net zero" in s)
    assert nz.claim_type == ClaimType.TARGET

    neutral = next(c for s, c in by_span.items() if "carbon neutral" in s)
    assert neutral.claim_type == ClaimType.OFFSET and neutral.neutrality

    water = next(c for s, c in by_span.items() if s.startswith("Water withdrawal"))
    assert water.claimed_value == 1_200_000 and water.claimed_unit == "m3"

    assert any(c.claim_type == ClaimType.VAGUE for c in res.claims)
    assert not any("headquarters" in s for s in by_span)


def test_extract_then_assess_end_to_end(report, cfg):
    graph = load_graph(SAMPLES / "acme_graph.json")
    ext = HeuristicExtractor(vague_terms=cfg["rules"]["vague_terms"])
    claims = extract_claims(report, ext, cfg, org="acme", period=2025).claims
    result = assess(claims, graph, cfg)
    assert result.n_claims == len(claims) >= 8
    labels = {p.label.value for p in result.proofs}
    assert {"supported", "weightless", "contradicted"} <= labels
    for p in result.proofs:  # every proof still points at the report text
        assert report.text[p.char_range[0] : p.char_range[1]] == p.span
