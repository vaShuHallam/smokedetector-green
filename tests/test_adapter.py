import json

from esgproof.adapters import load_emeraldmind_kpis, map_kpi, normalise_unit


def test_normalise_unit():
    assert normalise_unit("MMT CO2e") == ("tCO2e", 1e6)
    assert normalise_unit("Thousand tonnes CO2e") == ("tCO2e", 1e3)
    assert normalise_unit("percent") == ("%", 1.0)
    assert normalise_unit("megaliters") == ("m3", 1e3)
    assert normalise_unit("kgCO2e/kg") is None  # intensity


def test_map_kpi():
    assert map_kpi("Total scope 1 + scope 2 greenhouse-gas emissions", "tCO2e") == "ghg_scope12"
    assert map_kpi("Scope 3 category 1 GHG emissions", "tCO2e") is None
    assert map_kpi("Percentage of electricity from renewable sources", "%") == "energy_renewable_share"
    assert map_kpi("GHG emissions per unit of production volume", "tCO2e") is None


def test_loader_majority_and_ambiguity(tmp_path):
    d = tmp_path / "kpis" / "acme_2023_kpis"
    d.mkdir(parents=True)
    obs = lambda v, page: {"title": "Scope 1 GHG emissions", "page": page, "observations": [
        {"value": v, "unit": "tCO2e", "kind": "achieved", "year": 2023}]}
    tie = lambda v, page: {"title": "Scope 2 GHG emissions", "page": page, "observations": [
        {"value": v, "unit": "tCO2e", "kind": "achieved", "year": 2023}]}
    (d / "page_001_kpis.json").write_text(json.dumps([obs(100, 1), obs(100, 1), obs(999, 1), tie(5, 1), tie(6, 1)]))
    graph, report = load_emeraldmind_kpis(tmp_path / "kpis")
    s1 = graph.observations("acme", kpi="ghg_scope1", period=2023)
    assert [o.value for o in s1] == [100]          # majority kept
    assert graph.observations("acme", kpi="ghg_scope2") == []  # tie dropped
    assert report["summary"]["ambiguous_dropped"] == 1
