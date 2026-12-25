import csv
import json

import pytest

from esgproof.__main__ import main
from esgproof.datasets import claim_from_item, load_emeralddata
from esgproof.evaluate import binary_metrics, reason_type_table, to_binary
from esgproof.extract import HeuristicExtractor
from esgproof.schema import ClaimType, Label

ROWS = [
    (1, "Acme cut scope 1 emissions to 12,000 tCO2e in 2022.", "not_greenwashing", "Acme Corp", "Specific and verifiable."),
    (2, "Acme is an eco-friendly brand that cares deeply about the planet.", "greenwashing", "Acme Corp", "Vague, fitting Type 1 greenwashing."),
    (3, "Acme's deliveries are carbon neutral.", "greenwashing", "Acme Corp", "Relies on offsets, fitting Type 4 greenwashing."),
    (4, "Acme will reach net zero by 2040.", "not_greenwashing", "Acme Corp", "A dated commitment."),
]


@pytest.fixture
def csv_path(tmp_path):
    p = tmp_path / "emerald_data.csv"
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["unique_id", "claim", "gold_label", "company", "justification"])
        w.writerows(ROWS)
    return p


def test_load_and_silver_types(csv_path):
    items = load_emeralddata(csv_path)
    assert len(items) == 4 and items[0].org_id == "acme-corp"
    assert [i.silver_type for i in items] == [None, 1, 4, None]
    assert len(load_emeralddata(csv_path, limit=2)) == 2


def test_claim_from_item_types_claims(csv_path, cfg):
    ext = HeuristicExtractor(vague_terms=cfg["rules"]["vague_terms"])
    claims = [claim_from_item(i, ext, cfg, period=2022) for i in load_emeralddata(csv_path)]
    assert [c.claim_type for c in claims] == [ClaimType.KPI, ClaimType.VAGUE, ClaimType.OFFSET, ClaimType.TARGET]
    assert claims[0].kpis == ["ghg_scope1"] and claims[0].span == ROWS[0][1]


def test_label_mapping():
    assert to_binary(Label.SUPPORTED) == "not_greenwashing"
    assert to_binary(Label.WEIGHTLESS) == "greenwashing"
    assert to_binary(Label.CONTRADICTED) == "greenwashing"
    assert to_binary(Label.UNVERIFIABLE) is None


def test_binary_metrics_counts_abstentions():
    gold = ["greenwashing", "greenwashing", "not_greenwashing", "not_greenwashing"]
    pred = ["greenwashing", None, "greenwashing", "not_greenwashing"]
    m = binary_metrics(gold, pred)
    assert m["coverage"] == 0.75
    assert m["accuracy_covered"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["accuracy_all"] == 0.5
    assert m["per_class_covered"]["greenwashing"] == {"precision": 0.5, "recall": 1.0, "f1": 0.6667, "support": 2}
    assert m["confusion"]["greenwashing"]["abstain"] == 1


def test_reason_type_table():
    t = reason_type_table([(1, ["R4"]), (4, ["R2", "R7"]), (None, [])])
    assert t == {"Type 1": {"R4": 1}, "Type 4": {"R2": 1, "R7": 1}, "none": {"-": 1}}


def test_cli_eval_emerald(csv_path, tmp_path, capsys):
    out = tmp_path / "res.json"
    main(["eval-emerald", str(csv_path), "--period", "2022", "--out", str(out)])
    res = json.loads(out.read_text())
    assert res["metrics"]["n"] == 4 and len(res["items"]) == 4
    # Without an evidence graph only the vague claim (R4) gets a verdict.
    assert res["metrics"]["coverage"] == 0.25


def test_company_aliases_merge():
    from esgproof.datasets import EmeraldItem

    ids = {EmeraldItem(unique_id=1, claim="x", gold_label="greenwashing", company=c).org_id
           for c in ["Nestlé", "Nestle", "Nestlé UK"]}
    assert ids == {"nestle"}
    assert EmeraldItem(unique_id=2, claim="x", gold_label="greenwashing", company="Amazon Web Services").org_id == "amazon"


def test_eval_stops_after_five_failures_in_a_row(csv_path, tmp_path, monkeypatch):
    import esgproof.__main__ as cli

    class Broken:
        name = "broken"

        def extract(self, *a, **k):
            raise RuntimeError("connection refused")

    monkeypatch.setattr(cli, "_extractor", lambda *a, **k: Broken())
    rows = [(i, "Acme is green.", "greenwashing", "Acme", "") for i in range(10, 17)]
    with open(csv_path, "a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(rows)
    with pytest.raises(SystemExit) as exc:
        main(["eval-emerald", str(csv_path), "--out", str(tmp_path / "r.json")])
    assert "5 claims in a row failed" in str(exc.value)


def test_period_given_as_text_is_parsed(cfg):
    from esgproof.datasets import EmeraldItem
    from esgproof.extract.claims import parse_year

    assert [parse_year(v) for v in (2022, "2022", "FY2022", "2022-2023", "n/a", None)] == [2022, 2022, 2022, 2022, None, None]

    class Ext:
        name = "x"

        def extract(self, *a):
            return [{"span": "x", "claim_type": "kpi", "period": "FY2021"}]

    item = EmeraldItem(unique_id=1, claim="x", gold_label="greenwashing", company="Acme")
    assert claim_from_item(item, Ext(), cfg, period=2023).period == 2021


def test_split_is_stratified_disjoint_and_stable():
    from esgproof.datasets import EmeraldItem, split_items

    items = [EmeraldItem(unique_id=i, claim="x", gold_label="greenwashing" if i % 3 == 0 else "not_greenwashing",
                         company="A") for i in range(300)]
    dev, test = split_items(items, "dev"), split_items(items, "test")
    assert len(dev) + len(test) == 300 and not {i.unique_id for i in dev} & {i.unique_id for i in test}
    assert sum(i.gold_label == "greenwashing" for i in dev) == 30  # 30% of 100
    assert [i.unique_id for i in split_items(items, "dev")] == [i.unique_id for i in dev]


def test_future_year_from_model_is_not_the_reporting_period(cfg):
    from esgproof.datasets import EmeraldItem

    class Ext:
        name = "x"

        def extract(self, *a):
            return [{"span": "x", "claim_type": "target", "period": 2040}]

    item = EmeraldItem(unique_id=1, claim="We will be net zero by 2040", gold_label="not_greenwashing", company="Acme")
    assert claim_from_item(item, Ext(), cfg, period=2022).period == 2022


def test_cli_set_override_and_split(csv_path, tmp_path):
    out = tmp_path / "r.json"
    main(["eval-emerald", str(csv_path), "--split", "test", "--set", "rules.R1_mode=lenient", "--out", str(out)])
    res = json.loads(out.read_text())
    assert res["split"] == "test" and res["overrides"] == ["rules.R1_mode=lenient"]
