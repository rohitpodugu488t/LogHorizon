import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from loguru import logger as _logger

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_DEFAULT_CONFIG_PATH = os.path.join(_REPO_ROOT, "config.json")
_CONFIG_PATH_ENV = "API_CONFIG_PATH"
_API_KEY_ENV = "SUBQ_API_KEY"
_PRIMARY_SECTION = "subq"
# Older local configuration used a provider-specific section name. Keep reading
# it so existing checkouts keep working, but prefer the neutral "subq" section.
_LEGACY_SECTIONS = ("gemini3pro",)
_API_KEY_PLACEHOLDERS = {"YOUR_SUBQ_API_KEY"}

_DEFAULT_API_BASE = "https://api.subq.ai/v1"
_DEFAULT_REASONING_EFFORT = "high"
_REASONING_EFFORTS = ("low", "high", "max")

_CLIENT_TIMEOUT_SECONDS = 1800.0
_MAX_ATTEMPTS = 3
_BACKOFF_BASE_SECONDS = 2.0
_MAX_RETRY_DELAY_SECONDS = 60.0


class ConfigError(RuntimeError):
    """Raised when LogHorizon configuration is missing or invalid."""


class ModelAPIError(RuntimeError):
    """A classified SubQ response failure.

    The message intentionally contains only a category and optional HTTP
    status, never the provider's raw error text or credentials.
    """

    def __init__(self, message: str, category: str, *, retryable: bool = False,
                 status_code: Optional[int] = None,
                 diagnostics: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.category = category
        self.retryable = retryable
        self.status_code = status_code
        self.diagnostics = diagnostics or {}


@dataclass
class ModelResponse:
    """Completed model answer plus structured, non-sensitive diagnostics."""

    text: str
    diagnostics: Dict[str, Any] = field(default_factory=dict)


def _resolve_config_path(config_path: Optional[str] = None) -> str:
    """Resolve a configuration path to an absolute path.

    Relative paths (including a relative API_CONFIG_PATH) are resolved against
    the repository root, matching the behaviour of the original loader.
    """
    path = config_path or os.environ.get(_CONFIG_PATH_ENV) or _DEFAULT_CONFIG_PATH
    path = os.path.expanduser(path)
    if not os.path.isabs(path):
        path = os.path.join(_REPO_ROOT, path)
    return os.path.abspath(path)


def _select_model_config(meta_config: Dict[str, Any], config_path: str):
    for section in (_PRIMARY_SECTION, *_LEGACY_SECTIONS):
        value = meta_config.get(section)
        if isinstance(value, dict):
            return section, value
    expected = ", ".join(repr(section) for section in (_PRIMARY_SECTION, *_LEGACY_SECTIONS))
    raise ConfigError(
        f"No model configuration found in {config_path}. "
        f"Expected a JSON object under one of: {expected}."
    )


def _load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    path = _resolve_config_path(config_path)
    try:
        # utf-8-sig accepts both plain UTF-8 and files saved with a BOM.
        with open(path, "r", encoding="utf-8-sig") as f:
            meta_config = json.load(f)
    except FileNotFoundError as exc:
        raise ConfigError(
            f"Configuration file not found: {path}. "
            f"Copy config.example.json to config.json, or set {_CONFIG_PATH_ENV}."
        ) from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(
            f"Configuration file is not valid JSON: {path} "
            f"(line {exc.lineno}, column {exc.colno})."
        ) from exc
    except OSError as exc:
        raise ConfigError(f"Could not read configuration file: {path}: {exc}") from exc

    if not isinstance(meta_config, dict):
        raise ConfigError(f"Configuration file must contain a JSON object: {path}")

    section, model_config = _select_model_config(meta_config, path)

    api_key = os.environ.get(_API_KEY_ENV) or model_config.get("api_key")
    api_key = str(api_key).strip() if api_key is not None else ""
    if not api_key or api_key in _API_KEY_PLACEHOLDERS:
        raise ConfigError(
            f"SubQ API key is not configured. Set {_API_KEY_ENV} or add "
            f"'api_key' under '{section}' in {path}."
        )

    model = model_config.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ConfigError(
            f"Model name is not configured. Add a non-empty 'model' under "
            f"'{section}' in {path}."
        )
    model = model.strip()
    if model.endswith("-latest"):
        raise ConfigError(
            f"Model '{model}' is a moving alias. Use a versioned model ID "
            f"such as 'subq-savant-1.4' under '{section}' in {path}."
        )

    api_base = model_config.get("base_url") or _DEFAULT_API_BASE
    if not isinstance(api_base, str) or not api_base.strip():
        raise ConfigError(
            f"'base_url' under '{section}' in {path} must be a non-empty string."
        )

    reasoning_effort = model_config.get("reasoning_effort", _DEFAULT_REASONING_EFFORT)
    if reasoning_effort not in _REASONING_EFFORTS:
        raise ConfigError(
            f"Invalid reasoning_effort {reasoning_effort!r} under '{section}' in {path}. "
            f"Expected one of: {', '.join(_REASONING_EFFORTS)}."
        )

    # temperature is intentionally not returned: SubQ Savant always samples at
    # 1, so an existing temperature field in config.json is accepted but ignored.
    return {
        "MODEL": model,
        "API_KEY": api_key,
        "API_BASE": api_base.rstrip("/"),
        "REASONING_EFFORT": reasoning_effort,
    }


configs = _load_config()


def _create_client(config: Optional[Dict[str, Any]] = None):
    """Create the OpenAI-compatible client without performing a request."""
    from openai import OpenAI

    active = config or configs
    # max_retries=0: the SDK must not retry underneath LogHorizon's own policy.
    return OpenAI(
        api_key=active["API_KEY"],
        base_url=active["API_BASE"],
        timeout=_CLIENT_TIMEOUT_SECONDS,
        max_retries=0,
    )


def _build_request_args(messages) -> Dict[str, Any]:
    return {
        "model": configs["MODEL"],
        "input": messages,
        "reasoning": {"effort": configs["REASONING_EFFORT"]},
        "stream": True,
    }


def _validate_request_options(temperature, tools, parallel_tool_calls):
    if temperature is not None and temperature != 1:
        raise ValueError(
            "SubQ Savant always samples at temperature 1; temperature is not configurable."
        )
    if tools:
        raise NotImplementedError(
            "Tool calling is not supported by LogHorizon's single-pass RCA pipeline."
        )
    if parallel_tool_calls:
        raise ValueError("parallel_tool_calls is not supported")


def _get(value, name, default=None):
    if value is None:
        return default
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _nested(value, *names):
    for name in names:
        value = _get(value, name)
        if value is None:
            return None
    return value


def _usage_dict(response) -> Dict[str, Optional[int]]:
    usage = _get(response, "usage")
    return {
        "input_tokens": _get(usage, "input_tokens"),
        "cached_input_tokens": _nested(usage, "input_tokens_details", "cached_tokens"),
        "output_tokens": _get(usage, "output_tokens"),
        "reasoning_tokens": _nested(usage, "output_tokens_details", "reasoning_tokens"),
        "total_tokens": _get(usage, "total_tokens"),
    }


def _extract_final_message(response):
    """Return (text, refusal, has_function_call) from the last message item."""
    output = _get(response, "output", []) or []
    last_text = None
    last_refusal = ""
    has_function_call = False
    for item in output:
        item_type = _get(item, "type")
        if item_type == "function_call":
            has_function_call = True
            continue
        if item_type != "message":
            continue
        text_parts = []
        refusal = ""
        for part in _get(item, "content", []) or []:
            part_type = _get(part, "type")
            if part_type == "output_text":
                text_parts.append(_get(part, "text", "") or "")
            elif part_type == "refusal":
                refusal += _get(part, "refusal", "") or ""
        last_text = "".join(text_parts)
        last_refusal = refusal
    return last_text, last_refusal, has_function_call


def _base_diagnostics(*, status, response, attempt, started,
                      failure_category=None, incomplete_reason=None,
                      event_counts=None):
    return {
        "event": "subq_response",
        "status": status,
        "response_id": _get(response, "id"),
        "response_status": _get(response, "status"),
        "model": _get(response, "model") or configs["MODEL"],
        "reasoning_effort": configs["REASONING_EFFORT"],
        "attempt": attempt,
        "duration_seconds": round(time.perf_counter() - started, 3),
        "usage": _usage_dict(response),
        "incomplete_reason": incomplete_reason,
        "failure_category": failure_category,
        "event_counts": event_counts or {},
    }


def _emit_diagnostic(record: Dict[str, Any]) -> None:
    message = "subq_response " + json.dumps(record, sort_keys=True, default=str)
    if record.get("status") == "completed":
        _logger.info(message)
    else:
        _logger.error(message)


def _retry_after_seconds(headers) -> Optional[float]:
    if not headers:
        return None
    value = headers.get("retry-after") or headers.get("Retry-After")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        pass
    try:
        from email.utils import parsedate_to_datetime
        from datetime import datetime, timezone

        when = parsedate_to_datetime(str(value))
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


def _retry_delay(attempt: int, retry_after: Optional[float] = None) -> float:
    delay = min(_MAX_RETRY_DELAY_SECONDS, _BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)))
    if retry_after is not None:
        delay = min(_MAX_RETRY_DELAY_SECONDS, max(delay, retry_after))
    return delay


def _classify_exception(exc: Exception) -> Dict[str, Any]:
    status = getattr(exc, "status_code", None)
    code = str(getattr(exc, "code", "") or "")
    name = type(exc).__name__.lower()
    headers = _get(_get(exc, "response"), "headers", {}) or {}
    retry_after = _retry_after_seconds(headers)

    if code in ("insufficient_credits", "insufficient_quota"):
        category, retryable = "insufficient_credits", False
    elif code in ("model_not_allowed", "model_not_found"):
        category, retryable = "model_access", False
    elif code in ("invalid_api_key", "authentication_error"):
        category, retryable = "authentication", False
    elif status == 429:
        category, retryable = "rate_limit", True
    elif status is not None and 500 <= int(status) < 600:
        category, retryable = "server_error", True
    elif status in (400, 422):
        category, retryable = "validation", False
    elif status == 401:
        category, retryable = "authentication", False
    elif status == 403:
        category, retryable = "model_access", False
    elif status == 404:
        category, retryable = "not_found", False
    elif "timeout" in name:
        category, retryable = "timeout", True
    elif "connection" in name:
        category, retryable = "connection", True
    else:
        category, retryable = "unknown", False

    return {
        "category": category,
        "retryable": retryable,
        "status_code": status,
        "retry_after": retry_after,
    }


def _category_from_code(code: Optional[str]) -> Optional[str]:
    if not code:
        return None
    mapping = {
        "insufficient_credits": "insufficient_credits",
        "insufficient_quota": "insufficient_credits",
        "model_not_allowed": "model_access",
        "model_not_found": "model_access",
        "invalid_api_key": "authentication",
        "authentication_error": "authentication",
        "rate_limit_exceeded": "rate_limit",
        "validation_error": "validation",
        "unsupported_value": "validation",
        "content_filter": "content_filter",
    }
    return mapping.get(str(code), "provider_error")


def _consume_stream(stream, *, started: float, attempt: int) -> ModelResponse:
    text_parts = []
    saw_refusal = False
    event_counts: Dict[str, int] = {}
    created_response = None
    terminal_response = None
    terminal_status = None
    error_code = None
    function_call_seen = False
    stream_error = None

    try:
        for event in stream:
            event_type = getattr(event, "type", "") or ""
            event_counts[event_type] = event_counts.get(event_type, 0) + 1

            if event_type == "response.created":
                created_response = _get(event, "response", created_response)
            elif event_type == "response.output_text.delta":
                text_parts.append(_get(event, "delta", "") or "")
            elif event_type == "response.refusal.delta":
                saw_refusal = True
            elif event_type == "response.refusal.done":
                saw_refusal = True
            elif event_type in ("response.output_item.added", "response.output_item.done"):
                if _get(_get(event, "item"), "type") == "function_call":
                    function_call_seen = True
            elif event_type.startswith("response.function_call_arguments"):
                function_call_seen = True
            elif event_type == "response.completed":
                terminal_status = "completed"
                terminal_response = _get(event, "response")
                break
            elif event_type == "response.incomplete":
                terminal_status = "incomplete"
                terminal_response = _get(event, "response")
                break
            elif event_type == "response.failed":
                terminal_status = "failed"
                terminal_response = _get(event, "response")
                break
            elif event_type == "error":
                terminal_status = "failed"
                error_code = _get(event, "code") or _nested(_get(event, "error"), "code")
                break
            # Reasoning and unknown non-terminal events are deliberately ignored.
    except Exception as exc:
        stream_error = exc
    finally:
        close = getattr(stream, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass

    response = terminal_response or created_response
    final_text, final_refusal, final_function_call = _extract_final_message(response)
    accumulated_text = "".join(text_parts)
    refusal = saw_refusal or bool(final_refusal)
    function_call_seen = function_call_seen or final_function_call
    incomplete_reason = _nested(response, "incomplete_details", "reason")
    error_code = error_code or _nested(response, "error", "code")
    status = terminal_status or "interrupted"

    if function_call_seen:
        diagnostics = _base_diagnostics(
            status="unsupported_tool_call", response=response, attempt=attempt,
            started=started, failure_category="unsupported_tool_call",
            event_counts=event_counts,
        )
        _emit_diagnostic(diagnostics)
        raise ModelAPIError(
            "SubQ returned an unsupported function call; LogHorizon does not execute tools.",
            "unsupported_tool_call", diagnostics=diagnostics,
        )

    if refusal:
        diagnostics = _base_diagnostics(
            status="refused", response=response, attempt=attempt, started=started,
            failure_category="refusal", event_counts=event_counts,
        )
        _emit_diagnostic(diagnostics)
        raise ModelAPIError(
            "SubQ refused the request; a refusal is not a valid RCA answer.",
            "refusal", diagnostics=diagnostics,
        )

    if status == "incomplete":
        diagnostics = _base_diagnostics(
            status="incomplete", response=response, attempt=attempt, started=started,
            failure_category="incomplete", incomplete_reason=incomplete_reason,
            event_counts=event_counts,
        )
        _emit_diagnostic(diagnostics)
        raise ModelAPIError(
            f"SubQ response was incomplete ({incomplete_reason or 'unknown reason'}).",
            "incomplete", diagnostics=diagnostics,
        )

    if status == "failed":
        category = _category_from_code(error_code) or "provider_error"
        diagnostics = _base_diagnostics(
            status="failed", response=response, attempt=attempt, started=started,
            failure_category=category, event_counts=event_counts,
        )
        _emit_diagnostic(diagnostics)
        raise ModelAPIError(
            f"SubQ response failed ({category}).", category, diagnostics=diagnostics,
        )

    if status == "interrupted":
        diagnostics = _base_diagnostics(
            status="interrupted", response=response, attempt=attempt, started=started,
            failure_category="interrupted", event_counts=event_counts,
        )
        if stream_error is not None:
            diagnostics["stream_error_category"] = _classify_exception(stream_error)["category"]
        _emit_diagnostic(diagnostics)
        raise ModelAPIError(
            "SubQ stream closed without a terminal response event.",
            "interrupted", diagnostics=diagnostics,
        )

    text = accumulated_text if final_text is None else final_text
    if not text.strip():
        diagnostics = _base_diagnostics(
            status="empty", response=response, attempt=attempt, started=started,
            failure_category="empty_response", event_counts=event_counts,
        )
        _emit_diagnostic(diagnostics)
        raise ModelAPIError(
            "SubQ returned an empty response.", "empty_response", diagnostics=diagnostics,
        )

    diagnostics = _base_diagnostics(
        status="completed", response=response, attempt=attempt, started=started,
        event_counts=event_counts,
    )
    _emit_diagnostic(diagnostics)
    return ModelResponse(text=text, diagnostics=diagnostics)


def get_response(messages, temperature: Optional[float] = None, tools=None,
                 parallel_tool_calls: bool = False) -> ModelResponse:
    """Run one SubQ Responses API request and return a completed answer.

    Raises ModelAPIError for refusals, incomplete/failed/interrupted streams,
    empty answers, and unsupported function calls. Partial text is never
    returned as a completed answer.
    """
    _validate_request_options(temperature, tools, parallel_tool_calls)
    request_args = _build_request_args(messages)
    client = _create_client()

    attempt = 0
    while attempt < _MAX_ATTEMPTS:
        attempt += 1
        started = time.perf_counter()
        try:
            stream = client.responses.create(**request_args)
        except Exception as exc:
            info = _classify_exception(exc)
            will_retry = info["retryable"] and attempt < _MAX_ATTEMPTS
            diagnostics = _base_diagnostics(
                status="retrying" if will_retry else "failed",
                response=None, attempt=attempt, started=started,
                failure_category=info["category"],
            )
            _emit_diagnostic(diagnostics)
            if will_retry:
                time.sleep(_retry_delay(attempt, info["retry_after"]))
                continue
            status = f" (HTTP {info['status_code']})" if info["status_code"] else ""
            raise ModelAPIError(
                f"SubQ request failed: {info['category']}{status}.",
                info["category"], retryable=info["retryable"],
                status_code=info["status_code"], diagnostics=diagnostics,
            ) from None

        # Once a stream exists, never retry: a partial stream may have been
        # delivered to the caller's answer accumulator.
        return _consume_stream(stream, started=started, attempt=attempt)

    raise ModelAPIError("SubQ request failed after retries.", "retry_exhausted")


def get_chat_completion(messages, temperature: Optional[float] = None, tools=None,
                        parallel_tool_calls: bool = False):
    return get_response(
        messages, temperature=temperature, tools=tools,
        parallel_tool_calls=parallel_tool_calls,
    ).text


if __name__ == "__main__":
    print(f"Model: {configs['MODEL']}")
    print(f"Reasoning effort: {configs['REASONING_EFFORT']}")
    response = get_chat_completion([{"role": "user", "content": "123+321=?"}])
    print(response)
