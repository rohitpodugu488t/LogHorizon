"""Backend tests. Provider calls are mocked; no API key or network is needed."""

import json
import os
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd

_TMP = tempfile.TemporaryDirectory(prefix="loghorizon-backend-test-")
_CONFIG = Path(_TMP.name) / "config.json"
_CONFIG.write_text(json.dumps({
    "subq": {
        "model": "subq-savant-1.4",
        "api_key": "test-placeholder",
        "base_url": "https://api.subq.ai/v1",
        "reasoning_effort": "high",
    }
}), encoding="utf-8")
os.environ["API_CONFIG_PATH"] = str(_CONFIG)

import app  # noqa: E402


class BackendTests(unittest.TestCase):
    def test_general_prompt_is_dataset_agnostic(self):
        messages = app._general_messages(
            "requests are timing out", "checkout-api", {"log": "\nhello"},
            1615266000, 1615267800, 5, ["checkout-1", "checkout-2"],
        )
        system = messages[0]["content"]
        self.assertNotIn("Bank", system)
        self.assertIn("Observed component identifiers: checkout-1, checkout-2", system)
        self.assertIn("requests are timing out", messages[1]["content"])
        self.assertIn("checkout-api", messages[1]["content"])

    def test_observed_components_come_from_uploaded_frames(self):
        frames = {
            "log": [("l.csv", pd.DataFrame({"cmdb_id": ["A"]}))],
            "metric": [("m.csv", pd.DataFrame({"cmdb_id": ["B"], "kpi_name": ["cpu"]}))],
            "trace": [("t.csv", pd.DataFrame({"cmdb_id": ["C"]}))],
        }
        self.assertEqual(app._observed_components(frames), ["A", "B", "C"])

    def test_provider_config_validation(self):
        self.assertEqual(app._provider_config({"provider": "subq"}), {"provider": "subq"})
        self.assertEqual(
            app._provider_config({"provider": "openai_compatible", "base_url": "http://x/v1", "model": "m"}),
            {"provider": "openai_compatible", "base_url": "http://x/v1", "model": "m"},
        )
        with self.assertRaises(ValueError):
            app._provider_config({"provider": "openai_compatible"})
        with self.assertRaises(ValueError):
            app._provider_config({"provider": "unknown"})

    def test_custom_provider_result_shape(self):
        class FakeCompletions:
            def create(self, **kwargs):
                return SimpleNamespace(
                    id="chatcmpl_test", model=kwargs["model"],
                    choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))],
                    usage=SimpleNamespace(
                        prompt_tokens=10, completion_tokens=2, total_tokens=12,
                        prompt_tokens_details=SimpleNamespace(cached_tokens=0),
                        completion_tokens_details=SimpleNamespace(reasoning_tokens=1),
                    ),
                )

        class FakeOpenAI:
            def __init__(self, **kwargs):
                self.chat = SimpleNamespace(completions=FakeCompletions())

        with mock.patch("openai.OpenAI", FakeOpenAI):
            response = app._run_custom_provider(
                [{"role": "user", "content": "x"}], "sk-test",
                {"provider": "openai_compatible", "base_url": "http://x/v1", "model": "m"},
            )
        self.assertEqual(response.text, "answer")
        self.assertEqual(response.diagnostics["usage"]["total_tokens"], 12)
        self.assertNotIn("sk-test", json.dumps(response.diagnostics))

    def test_saved_example_messages_match_manifest(self):
        messages, replay = app._example_messages()
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertEqual(app._local_tokens(messages), replay["prompt"]["local_full_prompt_tokens"])

    def test_window_validation(self):
        target, start, end = app.parse_window("2021-03-09T13:00", "2021-03-09T13:30")
        self.assertEqual((start, end, target), (1615266000, 1615267800, 1615266900))
        with self.assertRaises(ValueError):
            app.parse_window("2021-03-09T13:00", "2021-03-09T14:00")

    def test_forbidden_telemetry_schema_is_rejected(self):
        with self.assertRaises(ValueError):
            app._uploaded_frames({"log": [{"name": "bad.csv", "content": "a,b\n1,2\n"}]})

    def test_api_key_is_installed_then_restored(self):
        before = app.api_router.configs.get("API_KEY")
        sentinel = "sk-test-sentinel-not-a-real-key"
        with app.use_api_key(sentinel):
            self.assertEqual(app.api_router.configs["API_KEY"], sentinel)
        self.assertEqual(app.api_router.configs.get("API_KEY"), before)

    def test_result_payload_never_contains_key(self):
        sentinel = "sk-test-sentinel-not-a-real-key"
        response = SimpleNamespace(
            text='{"1":{"root cause component":"MG02","root cause reason":"network packet loss"}}',
            diagnostics={
                "status": "completed", "response_id": "resp_test", "response_status": "completed",
                "model": "subq-savant-1.4", "reasoning_effort": "high", "attempt": 1,
                "duration_seconds": 1.0, "usage": {"input_tokens": 10, "output_tokens": 2,
                "reasoning_tokens": 1, "cached_input_tokens": 0, "total_tokens": 12},
                "event_counts": {},
            },
        )
        with app.use_api_key(sentinel):
            payload = app._result_payload(response, 9)
        self.assertNotIn(sentinel, json.dumps(payload))

    def test_analyze_endpoint_streams_real_stage_events(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        response = app.api_router.ModelResponse(
            text='{"1":{"root cause component":"MG02","root cause reason":"network packet loss"}}',
            diagnostics={
                "status": "completed", "response_id": "resp_mock", "response_status": "completed",
                "model": "subq-savant-1.4", "reasoning_effort": "high", "attempt": 1,
                "duration_seconds": 2.5,
                "usage": {"input_tokens": 100, "output_tokens": 10, "reasoning_tokens": 7,
                          "cached_input_tokens": 0, "total_tokens": 110},
                "event_counts": {"response.completed": 1},
            },
        )
        key = "sk-test-request-key"
        body = json.dumps({"example": True, "api_key": key, "sample_interval": 5, "mode": "direct"})
        with mock.patch.object(app.api_router, "get_response", return_value=response):
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=30)
            connection.request("POST", "/api/analyze", body=body,
                               headers={"Content-Type": "application/json"})
            http_response = connection.getresponse()
            raw = http_response.read()
            connection.close()

        self.assertEqual(http_response.status, 200)
        self.assertNotIn(key.encode(), raw)
        events = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
        stages = [event["stage"] for event in events]
        self.assertEqual(stages, ["received", "telemetry_loaded", "context_built",
                                  "request_sent", "response_received", "complete"])
        final = events[-1]["result"]
        self.assertEqual(final["parsed"]["component"], "MG02")
        self.assertEqual(final["evaluation"]["strict_exact"], 1.0)


if __name__ == "__main__":
    unittest.main()
