"""R4 tests for the SubQ Responses API adapter.

All streams, responses and clients are fakes. No credentials or network
requests are required.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

# api_router loads configuration at import time; use a harmless temporary config.
_BOOTSTRAP_DIR = tempfile.TemporaryDirectory(prefix="loghorizon-r4-bootstrap-")
_BOOTSTRAP_CONFIG = Path(_BOOTSTRAP_DIR.name) / "config.json"
_BOOTSTRAP_CONFIG.write_text(
    json.dumps(
        {
            "subq": {
                "model": "subq-savant-1.4",
                "api_key": "bootstrap-test-key",
                "base_url": "https://api.subq.ai/v1",
            }
        }
    ),
    encoding="utf-8",
)
os.environ["API_CONFIG_PATH"] = str(_BOOTSTRAP_CONFIG)
os.environ.pop("SUBQ_API_KEY", None)

from rca import api_router  # noqa: E402

TEST_CONFIG = {
    "MODEL": "subq-savant-1.4",
    "API_KEY": "sk-test-secret-value",
    "API_BASE": "https://api.subq.ai/v1",
    "REASONING_EFFORT": "high",
}


def event(event_type, **kwargs):
    return SimpleNamespace(type=event_type, **kwargs)


def usage(input_tokens=100, cached=10, output=40, reasoning=15, total=140):
    return SimpleNamespace(
        input_tokens=input_tokens,
        input_tokens_details=SimpleNamespace(cached_tokens=cached),
        output_tokens=output,
        output_tokens_details=SimpleNamespace(reasoning_tokens=reasoning),
        total_tokens=total,
    )


def response(*, response_id="resp_test", status="completed", model="subq-savant-1.4",
            usage_value="default", output=None, incomplete_details=None, error=None):
    return SimpleNamespace(
        id=response_id,
        status=status,
        model=model,
        usage=usage() if usage_value == "default" else usage_value,
        output=output or [],
        incomplete_details=incomplete_details,
        error=error,
    )


def reasoning_item():
    return SimpleNamespace(type="reasoning", encrypted_content="SECRET_REASONING")


def text_message(text):
    return SimpleNamespace(
        type="message",
        content=[SimpleNamespace(type="output_text", text=text)],
    )


def refusal_message(refusal):
    return SimpleNamespace(
        type="message",
        content=[SimpleNamespace(type="refusal", refusal=refusal)],
    )


def function_item():
    return SimpleNamespace(type="function_call", name="do_thing", arguments="{}")


class FakeStream:
    def __init__(self, events, error=None):
        self.events = list(events)
        self.error = error
        self.closed = False

    def __iter__(self):
        for item in self.events:
            yield item
        if self.error is not None:
            raise self.error

    def close(self):
        self.closed = True


class FakeResponses:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeHTTPError(Exception):
    def __init__(self, status_code, code=None, headers=None, message="provider error"):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.response = SimpleNamespace(headers=headers or {})


class FakeConnectionError(Exception):
    pass


class FakeTimeoutError(Exception):
    pass


class ApiTestBase(unittest.TestCase):
    def setUp(self):
        self.configs_patcher = mock.patch.object(api_router, "configs", dict(TEST_CONFIG))
        self.configs_patcher.start()
        self.addCleanup(self.configs_patcher.stop)
        self.emit_patcher = mock.patch.object(api_router, "_emit_diagnostic")
        self.emit = self.emit_patcher.start()
        self.addCleanup(self.emit_patcher.stop)
        self.sleep_patcher = mock.patch.object(api_router.time, "sleep")
        self.sleep = self.sleep_patcher.start()
        self.addCleanup(self.sleep_patcher.stop)

    def _client(self, outcomes):
        responses = FakeResponses(outcomes)
        return SimpleNamespace(responses=responses), responses

    def run_success(self, outcomes, messages=None):
        client, responses = self._client(outcomes)
        with mock.patch.object(api_router, "_create_client", return_value=client):
            result = api_router.get_response(
                messages or [{"role": "user", "content": "PRIVATE TELEMETRY"}]
            )
        return result, responses

    def run_error(self, outcomes, messages=None):
        client, responses = self._client(outcomes)
        with mock.patch.object(api_router, "_create_client", return_value=client):
            with self.assertRaises(api_router.ModelAPIError) as raised:
                api_router.get_response(
                    messages or [{"role": "user", "content": "PRIVATE TELEMETRY"}]
                )
        return raised.exception, responses

    def completed_stream(self, text="answer", usage_value="default", extra_events=None):
        events = [
            event("response.created", response=response(status="in_progress", usage_value=None)),
            event("response.output_item.added", item=reasoning_item()),
            event("response.output_item.done", item=reasoning_item()),
        ]
        events.extend(extra_events or [])
        midpoint = max(1, len(text) // 2)
        events.extend([
            event("response.output_text.delta", delta=text[:midpoint]),
            event("response.output_text.delta", delta=text[midpoint:]),
            event("response.completed", response=response(
                usage_value=usage_value,
                output=[reasoning_item(), text_message(text)],
            )),
        ])
        return FakeStream(events)


class ConfigContractTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="loghorizon-r4-config-")
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "config.json"

    def write(self, payload):
        self.path.write_text(json.dumps(payload), encoding="utf-8")
        return str(self.path)

    def payload(self, **overrides):
        section = {
            "model": "subq-savant-1.4",
            "api_key": "test-key",
            "base_url": "https://api.subq.ai/v1",
        }
        section.update(overrides)
        return {"subq": section}

    def test_valid_reasoning_efforts(self):
        for effort in ("low", "high", "max"):
            loaded = api_router._load_config(self.write(self.payload(reasoning_effort=effort)))
            self.assertEqual(loaded["REASONING_EFFORT"], effort)

    def test_medium_reasoning_effort_is_rejected(self):
        with self.assertRaises(api_router.ConfigError):
            api_router._load_config(self.write(self.payload(reasoning_effort="medium")))

    def test_default_reasoning_effort_is_high(self):
        loaded = api_router._load_config(self.write(self.payload()))
        self.assertEqual(loaded["REASONING_EFFORT"], "high")

    def test_legacy_section_and_temperature_are_accepted_but_temperature_is_ignored(self):
        loaded = api_router._load_config(self.write({
            "gemini3pro": {
                "model": "subq-savant-1.4",
                "api_key": "test-key",
                "base_url": "https://api.subq.ai/v1",
                "temperature": 0.2,
            }
        }))
        self.assertEqual(loaded["MODEL"], "subq-savant-1.4")
        self.assertNotIn("TEMPERATURE", loaded)

    def test_latest_alias_is_rejected(self):
        with self.assertRaises(api_router.ConfigError):
            api_router._load_config(self.write(self.payload(model="subq-savant-latest")))

    def test_default_endpoint_is_subq(self):
        payload = self.payload()
        del payload["subq"]["base_url"]
        loaded = api_router._load_config(self.write(payload))
        self.assertEqual(loaded["API_BASE"], "https://api.subq.ai/v1")

    def test_versioned_model_is_preserved(self):
        loaded = api_router._load_config(self.write(self.payload()))
        self.assertEqual(loaded["MODEL"], "subq-savant-1.4")


class ClientConstructionTests(ApiTestBase):
    def test_client_timeout_retries_and_base_url(self):
        client = api_router._create_client(TEST_CONFIG)
        self.assertEqual(client.timeout, 1800.0)
        self.assertEqual(client.max_retries, 0)
        self.assertEqual(str(client.base_url).rstrip("/"), "https://api.subq.ai/v1")

    def test_request_construction_uses_versioned_model_and_high_effort(self):
        self.assertEqual(
            api_router._build_request_args([{"role": "user", "content": "hello"}]),
            {
                "model": "subq-savant-1.4",
                "input": [{"role": "user", "content": "hello"}],
                "reasoning": {"effort": "high"},
                "stream": True,
            },
        )


class StreamLifecycleTests(ApiTestBase):
    def test_completed_stream_multiple_deltas_and_request_fields(self):
        result, responses = self.run_success([self.completed_stream("Hello world")])
        self.assertEqual(result.text, "Hello world")
        self.assertEqual(result.diagnostics["status"], "completed")
        self.assertEqual(result.diagnostics["response_id"], "resp_test")
        self.assertEqual(result.diagnostics["reasoning_effort"], "high")
        self.assertGreaterEqual(result.diagnostics["duration_seconds"], 0)
        call = responses.calls[0]
        self.assertEqual(call["model"], "subq-savant-1.4")
        self.assertEqual(call["reasoning"], {"effort": "high"})
        self.assertTrue(call["stream"])
        self.assertNotIn("temperature", call)
        self.assertNotIn("tools", call)

    def test_reasoning_content_is_excluded_from_answer(self):
        stream = self.completed_stream("answer", extra_events=[
            event("response.reasoning_text.delta", delta="SECRET_REASONING_TEXT"),
            event("response.reasoning_text.done", text="SECRET_REASONING_TEXT"),
        ])
        result, _ = self.run_success([stream])
        self.assertEqual(result.text, "answer")
        self.assertNotIn("SECRET_REASONING", result.text)

    def test_usage_metadata_extraction(self):
        result, _ = self.run_success([self.completed_stream()])
        self.assertEqual(result.diagnostics["usage"], {
            "input_tokens": 100,
            "cached_input_tokens": 10,
            "output_tokens": 40,
            "reasoning_tokens": 15,
            "total_tokens": 140,
        })

    def test_missing_usage_is_recorded_as_unavailable(self):
        result, _ = self.run_success([self.completed_stream(usage_value=None)])
        self.assertEqual(result.diagnostics["usage"], {
            "input_tokens": None,
            "cached_input_tokens": None,
            "output_tokens": None,
            "reasoning_tokens": None,
            "total_tokens": None,
        })

    def test_refusal_is_not_a_valid_answer(self):
        stream = FakeStream([
            event("response.refusal.delta", delta="I cannot help."),
            event("response.refusal.done"),
            event("response.completed", response=response(
                output=[refusal_message("I cannot help.")],
            )),
        ])
        error, _ = self.run_error([stream])
        self.assertEqual(error.category, "refusal")
        self.assertEqual(error.diagnostics["status"], "refused")

    def test_incomplete_response_is_not_scored(self):
        stream = FakeStream([
            event("response.output_text.delta", delta="partial"),
            event("response.incomplete", response=response(
                status="incomplete",
                incomplete_details=SimpleNamespace(reason="max_output_tokens"),
            )),
        ])
        error, _ = self.run_error([stream])
        self.assertEqual(error.category, "incomplete")
        self.assertEqual(error.diagnostics["incomplete_reason"], "max_output_tokens")
        self.assertNotIn("partial", str(error))

    def test_failed_response(self):
        stream = FakeStream([
            event("response.failed", response=response(
                status="failed", error=SimpleNamespace(code="server_error"),
            )),
        ])
        error, _ = self.run_error([stream])
        self.assertEqual(error.category, "provider_error")

    def test_unexpected_stream_closure_is_interrupted(self):
        stream = FakeStream([
            event("response.created", response=response(status="in_progress")),
            event("response.output_text.delta", delta="partial"),
        ])
        error, _ = self.run_error([stream])
        self.assertEqual(error.category, "interrupted")

    def test_stream_iteration_error_is_interrupted_without_retry(self):
        stream = FakeStream(
            [event("response.output_text.delta", delta="partial")],
            error=FakeConnectionError("connection reset"),
        )
        error, responses = self.run_error([stream])
        self.assertEqual(error.category, "interrupted")
        self.assertEqual(len(responses.calls), 1)
        self.sleep.assert_not_called()
        self.assertEqual(error.diagnostics["stream_error_category"], "connection")

    def test_empty_response(self):
        error, _ = self.run_error([self.completed_stream("")])
        self.assertEqual(error.category, "empty_response")

    def test_unknown_nonterminal_event_is_ignored(self):
        stream = self.completed_stream("answer", extra_events=[
            event("response.some_future_event", payload={"x": 1}),
        ])
        result, _ = self.run_success([stream])
        self.assertEqual(result.text, "answer")

    def test_function_call_event_is_rejected(self):
        stream = FakeStream([
            event("response.output_item.added", item=function_item()),
            event("response.completed", response=response(output=[function_item()])),
        ])
        error, _ = self.run_error([stream])
        self.assertEqual(error.category, "unsupported_tool_call")

    def test_function_call_in_final_response_is_rejected(self):
        stream = FakeStream([
            event("response.completed", response=response(output=[function_item()])),
        ])
        error, _ = self.run_error([stream])
        self.assertEqual(error.category, "unsupported_tool_call")


class RetryPolicyTests(ApiTestBase):
    def test_429_retries_and_respects_retry_after(self):
        result, responses = self.run_success([
            FakeHTTPError(429, headers={"retry-after": "7"}),
            self.completed_stream("ok"),
        ])
        self.assertEqual(result.text, "ok")
        self.assertEqual(len(responses.calls), 2)
        self.sleep.assert_called_once_with(7.0)

    def test_5xx_retries_with_exponential_backoff(self):
        result, responses = self.run_success([
            FakeHTTPError(503),
            self.completed_stream("ok"),
        ])
        self.assertEqual(result.text, "ok")
        self.assertEqual(len(responses.calls), 2)
        self.sleep.assert_called_once_with(2.0)

    def test_permanent_4xx_is_not_retried(self):
        error, responses = self.run_error([FakeHTTPError(400)])
        self.assertEqual(error.category, "validation")
        self.assertEqual(len(responses.calls), 1)
        self.sleep.assert_not_called()

    def test_authentication_failure_is_not_retried(self):
        error, responses = self.run_error([FakeHTTPError(401)])
        self.assertEqual(error.category, "authentication")
        self.assertEqual(len(responses.calls), 1)

    def test_insufficient_credits_is_permanent_even_on_429(self):
        error, responses = self.run_error([
            FakeHTTPError(429, code="insufficient_credits"),
        ])
        self.assertEqual(error.category, "insufficient_credits")
        self.assertEqual(len(responses.calls), 1)

    def test_model_access_failure(self):
        error, responses = self.run_error([
            FakeHTTPError(403, code="model_not_allowed"),
        ])
        self.assertEqual(error.category, "model_access")
        self.assertEqual(len(responses.calls), 1)

    def test_connection_failure_retries(self):
        result, responses = self.run_success([
            FakeConnectionError("reset"),
            self.completed_stream("ok"),
        ])
        self.assertEqual(result.text, "ok")
        self.assertEqual(len(responses.calls), 2)
        self.sleep.assert_called_once_with(2.0)

    def test_timeout_retries(self):
        result, responses = self.run_success([
            FakeTimeoutError("timed out"),
            self.completed_stream("ok"),
        ])
        self.assertEqual(result.text, "ok")
        self.assertEqual(len(responses.calls), 2)

    def test_retry_budget_is_bounded(self):
        error, responses = self.run_error([
            FakeHTTPError(500),
            FakeHTTPError(500),
            FakeHTTPError(500),
        ])
        self.assertEqual(error.category, "server_error")
        self.assertEqual(len(responses.calls), 3)
        self.assertEqual([call.args[0] for call in self.sleep.call_args_list], [2.0, 4.0])

    def test_no_retry_after_partial_stream(self):
        stream = FakeStream(
            [event("response.output_text.delta", delta="partial")],
            error=FakeConnectionError("reset"),
        )
        error, responses = self.run_error([stream])
        self.assertEqual(error.category, "interrupted")
        self.assertEqual(len(responses.calls), 1)
        self.sleep.assert_not_called()

    def test_backoff_is_bounded(self):
        self.assertEqual(api_router._retry_delay(1), 2.0)
        self.assertEqual(api_router._retry_delay(2), 4.0)
        self.assertEqual(api_router._retry_delay(10), 60.0)
        self.assertEqual(api_router._retry_delay(1, retry_after=7), 7.0)
        self.assertEqual(api_router._retry_delay(1, retry_after=120), 60.0)


class RequestBoundaryTests(ApiTestBase):
    def test_tools_are_rejected(self):
        with self.assertRaises(NotImplementedError):
            api_router.get_response(
                [{"role": "user", "content": "x"}],
                tools=[{"type": "function", "name": "f"}],
            )

    def test_parallel_tool_calls_are_rejected(self):
        with self.assertRaises(ValueError):
            api_router.get_response(
                [{"role": "user", "content": "x"}], parallel_tool_calls=True,
            )

    def test_non_one_temperature_is_rejected(self):
        with self.assertRaises(ValueError):
            api_router.get_response([{"role": "user", "content": "x"}], temperature=0.2)

    def test_temperature_one_is_accepted_but_not_sent(self):
        result, responses = self.run_success(
            [self.completed_stream("ok")], messages=[{"role": "user", "content": "x"}]
        )
        self.assertEqual(result.text, "ok")
        self.assertNotIn("temperature", responses.calls[0])


class PrivacyTests(ApiTestBase):
    def test_api_key_and_prompt_are_not_in_diagnostics_or_errors(self):
        secret = TEST_CONFIG["API_KEY"]
        prompt = "PRIVATE TELEMETRY THAT MUST NOT BE LOGGED"
        error, _ = self.run_error(
            [FakeHTTPError(401, message=f"bad key {secret}")],
            messages=[{"role": "user", "content": prompt}],
        )
        emitted = json.dumps([call.args[0] for call in self.emit.call_args_list], default=str)
        self.assertNotIn(secret, str(error))
        self.assertNotIn(secret, emitted)
        self.assertNotIn(prompt, emitted)
        self.assertNotIn("encrypted_content", emitted)


if __name__ == "__main__":
    unittest.main()
