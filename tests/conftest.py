import json
from pathlib import Path

import pytest

from esgproof import load_claims, load_config, load_graph

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def graph():
    return load_graph(SAMPLES / "acme_graph.json")


@pytest.fixture
def claims():
    return load_claims(SAMPLES / "acme_claims.json")


@pytest.fixture
def expected():
    raw = json.loads((SAMPLES / "acme_claims.json").read_text())
    return {c["id"]: (c["expected"], c.get("expected_reasons", [])) for c in raw["claims"]}
