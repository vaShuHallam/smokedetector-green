from esgproof import load_config
from esgproof.extract import MockClient
from esgproof.extract.llm import CachedClient, client_from_config


def test_cache_reuses_replies_across_instances(tmp_path):
    calls = []
    inner = MockClient(lambda s, u: calls.append(u) or {"claims": [u]})
    path = tmp_path / "c.jsonl"
    a = CachedClient(inner, str(path), "local:m")
    assert a.complete_json("sys", "one") == {"claims": ["one"]}
    assert a.complete_json("sys", "one") == {"claims": ["one"]}
    assert len(calls) == 1 and a.hits == 1

    b = CachedClient(inner, str(path), "local:m")  # new process, same file
    assert b.complete_json("sys", "one") == {"claims": ["one"]} and len(calls) == 1
    c = CachedClient(inner, str(path), "local:other-model")  # different model -> miss
    c.complete_json("sys", "one")
    assert len(calls) == 2


def test_cache_survives_half_written_line(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text('{"key": "x", "reply": {"ok": 1}}\n{"key": "y", "rep')
    c = CachedClient(MockClient(lambda s, u: {}), str(path), "m")
    assert c._store == {"x": {"ok": 1}}


def test_client_from_config_wraps_when_cache_dir_set(tmp_path, monkeypatch):
    monkeypatch.setenv("ESGPROOF_CACHE_DIR", str(tmp_path))
    c = client_from_config(load_config(), "local")
    assert isinstance(c, CachedClient) and c.path.endswith("local__qwen2.5_7b-instruct.jsonl")
