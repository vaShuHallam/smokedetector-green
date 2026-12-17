import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from esgproof import load_config
from esgproof.extract import client_from_config
from esgproof.extract.llm import OpenAICompatibleClient


@pytest.fixture
def fake_server():
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            content = "not json" if len(seen) == 1 else '{"claims": [{"span": "x", "claim_type": "kpi"}]}'
            out = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1", seen
    srv.shutdown()


def test_openai_compatible_client_retries_on_bad_json(fake_server):
    url, seen = fake_server
    client = OpenAICompatibleClient(base_url=url, model="qwen2.5:7b-instruct")
    assert client.complete_json("sys", "user") == {"claims": [{"span": "x", "claim_type": "kpi"}]}
    assert client.calls == 2
    assert seen[0]["model"] == "qwen2.5:7b-instruct"
    assert seen[0]["response_format"] == {"type": "json_object"}
    assert seen[0]["messages"][0] == {"role": "system", "content": "sys"}


def test_provider_selection():
    cfg = load_config()
    assert isinstance(client_from_config(cfg), OpenAICompatibleClient)  # default: local
    assert client_from_config(cfg, "gpu").model.startswith("Qwen/")
    assert client_from_config(cfg, "groq").url.startswith("https://api.groq.com")
    with pytest.raises(ValueError):
        client_from_config(cfg, "nope")
