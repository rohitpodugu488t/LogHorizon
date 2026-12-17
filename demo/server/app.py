"""LogHorizon demo backend.

Serves the built replay UI and mediates optional live SubQ analyses.
The user API key is held in memory for one request only and is never logged,
persisted, or returned to the browser.
"""

import argparse
import io
import json
import mimetypes
import os
import re
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SERVER_DIR = Path(__file__).resolve().parent
DIST = ROOT / "demo" / "dist"
REPLAY_PATH = ROOT / "demo" / "src" / "data" / "mg02_replay.json"
REQUEST_PATH = ROOT / "demo" / "public" / "artifacts" / "mg02_request.txt"


def _bootstrap_config():
    """Allow the demo backend to start without a developer config.json."""
    if os.environ.get("API_CONFIG_PATH") or (ROOT / "config.json").exists():
        return
    directory = Path(tempfile.mkdtemp(prefix="loghorizon-demo-config-"))
    path = directory / "config.json"
    path.write_text(
        json.dumps({
            "subq": {
                "model": "subq-savant-1.4",
                "api_key": "bootstrap-placeholder",
                "base_url": "https://api.subq.ai/v1",
                "reasoning_effort": "high",
            }
        }),
        encoding="utf-8",
    )
    os.environ["API_CONFIG_PATH"] = str(path)


_bootstrap_config()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loguru import logger  # noqa: E402

from rca import api_router, run_sampling_balanced as pipeline  # noqa: E402
from main.evaluate import evaluate  # noqa: E402

logger.remove()

CONTEXT_LIMIT = 4_000_000
MAX_BODY_BYTES = 100 * 1024 * 1024
KEY_LOCK = threading.Lock()
_PREDICT_PATTERN = re.compile(
    r'{\s*'
    r'(?:"root cause occurrence datetime":\s*"(.*?)")?,?\s*'
    r'(?:"root cause component":\s*"(.*?)")?,?\s*'
    r'(?:"root cause reason":\s*"(.*?)")?\s*}'
)
LOCAL_TZ = timezone(timedelta(hours=8))


@contextmanager
def use_api_key(api_key):
    """Temporarily install a user key in the R4 adapter, then restore it.

    A lock serializes live requests so one user's key cannot be observed by
    another request in this single-process demo server.
    """
    with KEY_LOCK:
        previous = api_router.configs.get("API_KEY")
        api_router.configs["API_KEY"] = api_key
        try:
            yield
        finally:
            if previous is None:
                api_router.configs.pop("API_KEY", None)
            else:
                api_router.configs["API_KEY"] = previous


def parse_window(start_value, end_value):
    start = datetime.strptime(start_value, "%Y-%m-%dT%H:%M").replace(tzinfo=LOCAL_TZ)
    end = datetime.strptime(end_value, "%Y-%m-%dT%H:%M").replace(tzinfo=LOCAL_TZ)
    start_epoch, end_epoch = int(start.timestamp()), int(end.timestamp())
    if end_epoch - start_epoch != 1800:
        raise ValueError("The incident window must be exactly 30 minutes.")
    if start_epoch % 1800 != 0:
        raise ValueError("The incident window must align to a half-hour boundary.")
    return start_epoch + 900, start_epoch, end_epoch


def _example_messages():
    replay = json.loads(REPLAY_PATH.read_text(encoding="utf-8"))
    request = REQUEST_PATH.read_text(encoding="utf-8")
    import hashlib
    if hashlib.sha256(request.encode("utf-8")).hexdigest() != replay["prompt"]["sha256"]:
        raise RuntimeError("Saved request hash does not match the replay manifest.")
    marker = "Now, I need you to provide"
    index = request.index(marker)
    messages = [
        {"role": "system", "content": request[:index]},
        {"role": "user", "content": request[index:]},
    ]
    return messages, replay


def _uploaded_frames(telemetry):
    limits = {"log": 40 * 1024 * 1024, "metric": 40 * 1024 * 1024, "trace": 40 * 1024 * 1024}
    frames = {"log": [], "metric": [], "trace": []}
    total = 0
    for data_type in frames:
        for item in telemetry.get(data_type, []) or []:
            content = str(item.get("content", ""))
            name = str(item.get("name", f"{data_type}.csv"))
            total += len(content.encode("utf-8"))
            if total > MAX_BODY_BYTES:
                raise ValueError("Telemetry upload is too large.")
            frame = pd.read_csv(io.StringIO(content))
            if frame.empty:
                continue
            columns = set(frame.columns)
            if data_type == "log" and not {"timestamp", "value"} <= columns:
                raise ValueError(f"{name}: log CSV needs timestamp and value columns.")
            if data_type == "metric" and not (
                {"timestamp"} <= columns and columns & {"name", "kpi_name", "serviceName", "tc", "service"}
            ):
                raise ValueError(f"{name}: metric CSV needs timestamp and a KPI identity column.")
            if data_type == "trace" and not (
                {"cmdb_id"} <= columns and columns & {"timestamp", "startTime"}
            ):
                raise ValueError(f"{name}: trace CSV needs timestamp/startTime and cmdb_id.")
            frames[data_type].append((name, frame))
    return frames, total


def _period_data(frames, target, interval):
    period = {}
    kpi_selected = set()
    for data_type in ("log", "metric", "trace"):
        if not frames[data_type]:
            continue
        if data_type == "metric":
            period[data_type], kpi_selected = pipeline.extract_period_data_profile(
                frames[data_type], data_type, target, sample_interval=interval,
                selected_kpi=kpi_selected, profile="e0",
            )
        else:
            period[data_type], _ = pipeline.extract_period_data_profile(
                frames[data_type], data_type, target, sample_interval=interval,
                profile="e0",
            )
    if not period:
        raise ValueError("Provide at least one log, metric, or trace file.")
    return period, len(kpi_selected)


def _observed_components(frames):
    names = set()
    for items in frames.values():
        for _, frame in items:
            if "cmdb_id" in frame.columns:
                names.update(frame["cmdb_id"].dropna().astype(str))
            if "tc" in frame.columns:
                names.update(frame["tc"].dropna().astype(str))
    return sorted(names)


def _general_messages(issue, service, period, start, end, interval, components):
    start_local = datetime.fromtimestamp(start, LOCAL_TZ).strftime("%Y-%m-%d %H:%M:%S")
    end_local = datetime.fromtimestamp(end, LOCAL_TZ).strftime("%Y-%m-%d %H:%M:%S")
    telemetry = ""
    for name in sorted(period):
        telemetry += f"\n\n### {name.upper()} DATA" + period[name]
    component_text = ", ".join(components) if components else "not provided"
    system = (
        "You are an expert site reliability engineer performing root-cause analysis for a "
        "microservice incident. Analyze only the supplied telemetry.\n\n"
        f"Incident window: {start_local} to {end_local} (Asia/Shanghai, UTC+8).\n"
        "Telemetry timestamps are Unix epoch seconds (UTC); add 28800 seconds for local time.\n"
        f"Observed component identifiers: {component_text}.\n"
        f"Trace sampling interval: {interval} seconds.\n\n"
        "Correlate logs, metrics and traces. Prefer a component identifier present in the "
        "telemetry when the evidence supports it. Do not invent evidence.\n\n"
        "Return a JSON object in this shape, including only fields you can support:\n"
        '{"1":{"root cause occurrence datetime":"%Y-%m-%d %H:%M:%S",'
        '"root cause component":"...","root cause reason":"..."}}\n'
        "Do not wrap the JSON in markdown.\n\n"
        "TELEMETRY:" + telemetry
    )
    user = f"Issue: {issue}"
    if service:
        user += f"\nAffected service or incident: {service}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _local_tokens(messages):
    import tiktoken
    encoder = tiktoken.encoding_for_model("gpt-4o")
    return sum(len(encoder.encode(str(message.get("content", "")))) for message in messages)


def _provider_config(payload):
    provider = str(payload.get("provider", "subq")).strip().lower()
    if provider == "subq":
        return {"provider": "subq"}
    if provider == "openai_compatible":
        base_url = str(payload.get("base_url", "")).strip()
        model = str(payload.get("model", "")).strip()
        if not base_url or not model:
            raise ValueError("Base URL and model ID are required for an OpenAI-compatible endpoint.")
        return {"provider": provider, "base_url": base_url, "model": model}
    raise ValueError("Unsupported model provider.")


def _run_custom_provider(messages, api_key, provider):
    from openai import OpenAI

    client = OpenAI(
        api_key=api_key, base_url=provider["base_url"],
        timeout=1800.0, max_retries=0,
    )
    started = time.perf_counter()
    try:
        response = client.chat.completions.create(
            model=provider["model"], messages=messages,
        )
    except Exception as exc:
        info = api_router._classify_exception(exc)
        status = f" (HTTP {info['status_code']})" if info["status_code"] else ""
        raise api_router.ModelAPIError(
            f"Provider request failed: {info['category']}{status}.",
            info["category"], retryable=info["retryable"],
            status_code=info["status_code"],
        ) from None
    duration = time.perf_counter() - started
    usage = response.usage
    usage_dict = {
        "input_tokens": getattr(usage, "prompt_tokens", None),
        "cached_input_tokens": getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", None),
        "output_tokens": getattr(usage, "completion_tokens", None),
        "reasoning_tokens": getattr(getattr(usage, "completion_tokens_details", None), "reasoning_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }
    choice = response.choices[0]
    text = choice.message.content or ""
    diagnostics = {
        "status": "completed", "response_id": getattr(response, "id", None),
        "response_status": "completed", "model": getattr(response, "model", provider["model"]),
        "reasoning_effort": "provider default", "attempt": 1,
        "duration_seconds": round(duration, 3), "usage": usage_dict,
        "event_counts": {"chat.completions": 1},
        "failure_category": None, "incomplete_reason": None,
    }
    return SimpleNamespace(text=text, diagnostics=diagnostics)


def _parse_answer(answer):
    matches = _PREDICT_PATTERN.findall(str(answer))
    fields = {"timestamp": None, "component": None, "reason": None}
    if matches:
        timestamp, component, reason = matches[-1]
        fields = {"timestamp": timestamp or None, "component": component or None,
                  "reason": reason or None}
    return fields


def _evaluation(answer, scoring_points):
    passed, failed, score = evaluate(answer, scoring_points)
    return {
        "strict_exact": 1.0 if score == 1.0 else 0.0,
        "mean_fractional": score,
        "at_least_one_partial": 1.0 if score > 0 else 0.0,
        "passed": passed,
        "failed": failed,
    }


def _result_payload(response, local_tokens, example=None, context_limit=CONTEXT_LIMIT):
    diagnostics = response.diagnostics or {}
    usage = diagnostics.get("usage") or {}
    payload = {
        "answer": response.text,
        "parsed": _parse_answer(response.text),
        "local_full_prompt_tokens": local_tokens,
        "provider_usage": usage,
        "input_millions": (usage.get("input_tokens") or 0) / 1_000_000,
        "context_limit": context_limit,
        "context_utilization": (
            (usage.get("input_tokens") or 0) / context_limit if context_limit else None
        ),
        "response_id": diagnostics.get("response_id"),
        "response_status": diagnostics.get("response_status"),
        "status": diagnostics.get("status"),
        "model": diagnostics.get("model"),
        "reasoning_effort": diagnostics.get("reasoning_effort"),
        "attempt": diagnostics.get("attempt"),
        "duration_seconds": diagnostics.get("duration_seconds"),
        "event_counts": diagnostics.get("event_counts"),
        "failure_category": diagnostics.get("failure_category"),
        "incomplete_reason": diagnostics.get("incomplete_reason"),
    }
    if example is not None:
        payload["ground_truth"] = example["case"]["ground_truth"]
        payload["evaluation"] = _evaluation(
            response.text,
            pd.read_csv(ROOT / "dataset/Bank/query.csv").iloc[18]["scoring_points"],
        )
        payload["saved_replay_score"] = example["case"]["score"]
    return payload


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "http://127.0.0.1:5173")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def _stream_start(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Cache-Control", "no-store")
        self._cors()
        self.end_headers()

    def _emit(self, payload):
        data = (json.dumps(payload) + "\n").encode("utf-8")
        self.wfile.write(f"{len(data):X}\r\n".encode("ascii") + data + b"\r\n")
        self.wfile.flush()

    def _stream_end(self):
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        if self.path == "/api/health":
            self._json(200, {
                "status": "ok", "model": api_router.configs.get("MODEL"),
                "reasoning_effort": api_router.configs.get("REASONING_EFFORT"),
            })
            return
        if self.path == "/api/example":
            self._json(200, json.loads(REPLAY_PATH.read_text(encoding="utf-8")))
            return
        self._static()

    def _static(self):
        if not DIST.exists():
            self._json(404, {"error": "Build the demo first: npm run build"})
            return
        requested = self.path.split("?", 1)[0].lstrip("/")
        path = (DIST / requested).resolve()
        if not str(path).startswith(str(DIST.resolve())):
            self._json(403, {"error": "Forbidden"})
            return
        if path.is_dir():
            path = path / "index.html"
        if not path.exists():
            path = DIST / "index.html"
        body = path.read_bytes()
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/api/analyze":
            self._json(404, {"error": "Not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_BODY_BYTES:
            self._json(413, {"error": "Request body is missing or too large."})
            return
        try:
            payload = json.loads(self.rfile.read(length))
        except json.JSONDecodeError:
            self._json(400, {"error": "Request body is not valid JSON."})
            return

        api_key = str(payload.get("api_key", "")).strip()
        if not api_key:
            self._json(400, {"error": {"category": "missing_api_key",
                                       "message": "Enter a model API key to run live analysis."}})
            return
        try:
            provider = _provider_config(payload)
        except ValueError as exc:
            self._json(400, {"error": str(exc)})
            return
        context_limit = CONTEXT_LIMIT if provider["provider"] == "subq" else None

        use_example = bool(payload.get("example"))
        interval = int(payload.get("sample_interval", 5))
        mode = payload.get("mode", "direct")
        if interval <= 0 or mode not in ("direct", "cot"):
            self._json(400, {"error": "Invalid sampling interval or mode."})
            return

        try:
            if use_example:
                messages, example = _example_messages()
                context = {"kind": "saved_example", "row_id": 18,
                           "window": [example["case"]["window_start"], example["case"]["window_end"]]}
            else:
                issue = str(payload.get("issue", "")).strip()
                if not issue:
                    raise ValueError("Describe the issue before analyzing.")
                service = str(payload.get("service", "")).strip()
                target, start, end = parse_window(payload.get("window_start"), payload.get("window_end"))
                frames, uploaded_bytes = _uploaded_frames(payload.get("telemetry", {}))
                example = None
                context = {"kind": "uploaded", "window": [start, end],
                           "uploaded_bytes": uploaded_bytes,
                           "files": {k: len(v) for k, v in frames.items()}}
        except Exception as exc:
            self._json(400, {"error": str(exc)})
            return

        self._stream_start()
        try:
            self._emit({"stage": "received", "context": context})
            if use_example:
                self._emit({"stage": "telemetry_loaded",
                            "counts": {"log": example["telemetry"]["log_records"],
                                       "metric": example["telemetry"]["metric_records"],
                                       "trace_spans": example["telemetry"]["trace_spans"],
                                       "kpi": example["telemetry"]["kpi_count"],
                                       "trace_ids": example["telemetry"]["trace_ids"]}})
            else:
                period, kpi_count = _period_data(frames, target, interval)
                source_counts = {
                    name: sum(len(df) for _, df in frames[name])
                    for name in ("log", "metric", "trace")
                }
                self._emit({"stage": "telemetry_loaded",
                            "counts": {"log": source_counts["log"],
                                       "metric": source_counts["metric"],
                                       "trace_spans": source_counts["trace"],
                                       "kpi": kpi_count,
                                       "files": sum(len(v) for v in frames.values())}})
                messages = _general_messages(
                    issue, service, period, start, end, interval,
                    _observed_components(frames),
                )

            local_tokens = _local_tokens(messages)
            self._emit({"stage": "context_built", "local_full_prompt_tokens": local_tokens,
                        "context_limit": context_limit,
                        "context_utilization_local": (
                            local_tokens / context_limit if context_limit else None
                        )})
            if provider["provider"] == "subq":
                request_model = api_router.configs.get("MODEL")
                request_effort = api_router.configs.get("REASONING_EFFORT")
            else:
                request_model = provider["model"]
                request_effort = "provider default"
            self._emit({"stage": "request_sent", "model": request_model,
                        "reasoning_effort": request_effort})
            if provider["provider"] == "subq":
                with use_api_key(api_key):
                    response = api_router.get_response(messages)
            else:
                response = _run_custom_provider(messages, api_key, provider)
            self._emit({"stage": "response_received", "status": response.diagnostics.get("status"),
                        "response_id": response.diagnostics.get("response_id")})
            self._emit({"stage": "complete", "result": _result_payload(
                response, local_tokens, example, context_limit=context_limit,
            )})
        except api_router.ModelAPIError as exc:
            self._emit({"stage": "error", "error": {
                "category": exc.category, "message": str(exc),
                "retryable": bool(exc.retryable), "status_code": exc.status_code,
            }})
        except Exception as exc:
            self._emit({"stage": "error", "error": {
                "category": "demo_error", "message": str(exc),
            }})
        finally:
            api_key = None
            self._stream_end()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"LogHorizon demo backend at http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
