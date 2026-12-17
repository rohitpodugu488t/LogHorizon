import { useEffect, useMemo, useRef, useState } from "react";
import exampleSummary from "./data/example_summary.json";
import recorded from "./data/recorded_view.json";
import { spanTree } from "./lib/replay.js";

const number = new Intl.NumberFormat("en-US");
const pct = (value, digits = 1) => `${(value * 100).toFixed(digits)}%`;

const STAGES = [
  ["received", "Incident received"],
  ["telemetry_loaded", "Telemetry loaded"],
  ["context_built", "Context assembled"],
  ["request_sent", "Savant request sent"],
  ["response_received", "Response received"],
  ["complete", "RCA parsed"],
];

const ERROR_LABELS = {
  missing_api_key: "API key required",
  authentication: "API key not accepted",
  rate_limit: "Rate limit reached",
  provider_error: "Model request failed",
  incomplete: "Response incomplete",
  refusal: "Request refused",
  interrupted: "Connection interrupted",
  empty_response: "Empty response",
  unsupported_tool_call: "Unsupported tool call",
  validation: "Request could not be validated",
  connection: "Connection failed",
  timeout: "Request timed out",
  demo_error: "Analysis failed",
  request_failed: "Analysis failed",
};
const ERROR_MESSAGES = {
  missing_api_key: "Enter a SubQ API key before starting the analysis.",
  authentication: "The SubQ API key was not accepted.",
  rate_limit: "SubQ is rate-limiting requests. Wait briefly and try again.",
  provider_error: "SubQ could not complete the request.",
  incomplete: "The model response was incomplete and was not scored.",
  refusal: "The model refused the request, so there is no RCA result.",
  interrupted: "The connection was interrupted before a complete response.",
  empty_response: "The model returned an empty response.",
  unsupported_tool_call: "The response required a tool this application does not execute.",
  validation: "The request could not be validated.",
  connection: "Could not reach SubQ. Check your connection and try again.",
  timeout: "The request timed out.",
  demo_error: "The analysis could not be completed.",
  request_failed: "The analysis could not be completed.",
};
const errorLabel = (category) => ERROR_LABELS[category] || "Analysis failed";
const errorMessage = (category) => ERROR_MESSAGES[category] || "The analysis could not be completed.";

function Mark() {
  return (
    <span className="brand-mark" aria-hidden="true">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
        <path d="M3 12h4l2-6 4 12 2-6h6" />
      </svg>
    </span>
  );
}

function Header({ onHome, right }) {
  return (
    <header className="topbar">
      <a className="brand" href="#" onClick={(event) => { event.preventDefault(); onHome?.(); }}>
        <Mark /><span>LogHorizon</span>
      </a>
      <div className="topbar-spacer" />
      {right}
    </header>
  );
}

function KeyInput({ value, onChange, id = "api-key" }) {
  const [visible, setVisible] = useState(false);
  return (
    <div className="key-wrap">
      <input
        id={id}
        className="text-input mono"
        type={visible ? "text" : "password"}
        value={value}
        autoComplete="off"
        spellCheck="false"
        placeholder="sk-…"
        onChange={(event) => onChange(event.target.value)}
      />
      <button type="button" className="key-toggle" onClick={() => setVisible((v) => !v)}>
        {visible ? "Hide" : "Show"}
      </button>
    </div>
  );
}

function FileField({ label, accept, files, onChange }) {
  const inputRef = useRef(null);
  return (
    <div className="file-field">
      <div className="file-head">
        <span>{label}</span>
        <button type="button" className="text-button" onClick={() => inputRef.current?.click()}>Choose files</button>
      </div>
      <input
        ref={inputRef}
        type="file"
        multiple
        accept={accept}
        onChange={(event) => onChange(Array.from(event.target.files || []))}
        hidden
      />
      <div className="file-drop" onClick={() => inputRef.current?.click()}>
        {files.length ? (
          files.map((file) => <span className="chip" key={file.name}>{file.name}</span>)
        ) : (
          <span className="file-empty">CSV files · drop-in via file picker</span>
        )}
      </div>
    </div>
  );
}

function Home({ onLive, onRecorded }) {
  const [issue, setIssue] = useState("");
  const [service, setService] = useState("");
  const [provider, setProvider] = useState("subq");
  const [customModel, setCustomModel] = useState("");
  const [customBase, setCustomBase] = useState("");
  const [windowStart, setWindowStart] = useState("");
  const [windowEnd, setWindowEnd] = useState("");
  const [interval, setIntervalValue] = useState(5);
  const [apiKey, setApiKey] = useState("");
  const [files, setFiles] = useState({ log: [], metric: [], trace: [] });
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const setFilesFor = (type) => (selected) => setFiles((current) => ({ ...current, [type]: selected }));

  const submitOwnIncident = async () => {
    setError("");
    if (!issue.trim()) return setError("Describe the issue you are investigating.");
    if (!windowStart || !windowEnd) return setError("Provide the incident start and end time.");
    if (!files.log.length && !files.metric.length && !files.trace.length) {
      return setError("Add at least one log, metric, or trace CSV.");
    }
    if (!apiKey.trim()) return setError("Enter a model API key to run live analysis.");
    if (provider === "openai_compatible" && (!customBase.trim() || !customModel.trim())) {
      return setError("Enter the compatible endpoint base URL and model ID.");
    }
    setBusy(true);
    try {
      const telemetry = { log: [], metric: [], trace: [] };
      for (const type of ["log", "metric", "trace"]) {
        for (const file of files[type]) {
          telemetry[type].push({ name: file.name, content: await file.text() });
        }
      }
      const payload = {
        issue: issue.trim(), service: service.trim(),
        provider, base_url: customBase.trim(), model: customModel.trim(),
        window_start: windowStart, window_end: windowEnd,
        sample_interval: Number(interval), mode: "direct",
        api_key: apiKey.trim(), telemetry,
      };
      setApiKey("");
      onLive(payload, { example: false, title: issue.trim() });
    } finally {
      setBusy(false);
    }
  };

  const submitExampleLive = () => {
    setError("");
    if (!apiKey.trim()) return setError("Enter a model API key above to run the example live.");
    const payload = {
      example: true, api_key: apiKey.trim(),
      provider, base_url: customBase.trim(), model: customModel.trim(),
      sample_interval: Number(interval), mode: "direct",
    };
    setApiKey("");
    onLive(payload, { example: true, title: "MG02 packet-loss example" });
  };

  return (
    <div className="app-shell">
      <Header onHome={() => {}} right={<span className="replay-pill static-label">LONG-CONTEXT RCA</span>} />
      <main className="landing">
        <section className="landing-hero">
          <div className="eyebrow">Incident investigation · SubQ Savant 1.4</div>
          <h1>What issue are you investigating?</h1>
          <p className="hero-lead">
            Understand the whole incident, not just the snippets. LogHorizon assembles logs, metrics,
            and distributed traces into one long-context request so Savant can reason across the full
            incident window.
          </p>

          <div className="investigation-card">
            <label className="form-label" htmlFor="issue">Issue description</label>
            <textarea
              id="issue"
              className="issue-input"
              rows={4}
              value={issue}
              onChange={(event) => setIssue(event.target.value)}
              placeholder="Describe the issue... e.g. API latency has increased, requests are timing out, or a service is experiencing elevated memory usage."
            />

            <div className="form-grid two">
              <div>
                <label className="form-label" htmlFor="service">Affected service or incident</label>
                <input id="service" className="text-input" value={service}
                  onChange={(event) => setService(event.target.value)} placeholder="e.g. checkout-api / MG02" />
              </div>
              <div>
                <label className="form-label" htmlFor="provider">Model provider</label>
                <select id="provider" className="text-input" value={provider}
                  onChange={(event) => setProvider(event.target.value)}>
                  <option value="subq">SubQ Savant 1.4 (recommended)</option>
                  <option value="openai_compatible">OpenAI-compatible endpoint</option>
                </select>
              </div>
              {provider === "openai_compatible" && (
                <>
                  <div>
                    <label className="form-label" htmlFor="custom-base">Endpoint base URL</label>
                    <input id="custom-base" className="text-input mono" value={customBase}
                      onChange={(event) => setCustomBase(event.target.value)}
                      placeholder="https://api.example.com/v1" />
                  </div>
                  <div>
                    <label className="form-label" htmlFor="custom-model">Model ID</label>
                    <input id="custom-model" className="text-input mono" value={customModel}
                      onChange={(event) => setCustomModel(event.target.value)}
                      placeholder="provider-model-id" />
                  </div>
                </>
              )}
              <div>
                <label className="form-label" htmlFor="start">Window start (UTC+8)</label>
                <input id="start" type="datetime-local" className="text-input" value={windowStart}
                  onChange={(event) => setWindowStart(event.target.value)} />
              </div>
              <div>
                <label className="form-label" htmlFor="end">Window end (UTC+8)</label>
                <input id="end" type="datetime-local" className="text-input" value={windowEnd}
                  onChange={(event) => setWindowEnd(event.target.value)} />
              </div>
              <div>
                <label className="form-label" htmlFor="interval">Trace sampling interval (s)</label>
                <input id="interval" type="number" min="1" max="300" className="text-input"
                  value={interval} onChange={(event) => setIntervalValue(event.target.value)} />
              </div>
              <div>
                <label className="form-label" htmlFor="api-key">Model API key</label>
                <KeyInput value={apiKey} onChange={setApiKey} />
                <p className="hint">Kept in memory for this request only. SubQ Savant 1.4 is recommended for long incident context.</p>
              </div>
            </div>

            <div className="upload-grid">
              <FileField label="Logs" accept=".csv" files={files.log} onChange={setFilesFor("log")} />
              <FileField label="Metrics" accept=".csv" files={files.metric} onChange={setFilesFor("metric")} />
              <FileField label="Traces" accept=".csv" files={files.trace} onChange={setFilesFor("trace")} />
            </div>

            {error && <div className="form-error" role="alert">{error}</div>}
            <div className="form-actions">
              <button className="primary-button" onClick={submitOwnIncident} disabled={busy}>
                {busy ? "Preparing…" : "Analyze incident"} <span aria-hidden="true">→</span>
              </button>
              <span className="hint">One model request. Complete telemetry is preserved.</span>
            </div>
          </div>
        </section>

        <section className="example-card">
          <div>
            <div className="eyebrow">No issue handy?</div>
            <h2>Explore an example incident.</h2>
            <p>
              Investigate a real MG02 packet-loss incident using its telemetry from the OpenRCA Bank
              dataset. The recorded execution processed <strong>{number.format(exampleSummary.input_tokens)}</strong>
              {" "}input tokens and scored <strong>{exampleSummary.recorded_score.toFixed(1)}</strong>.
            </p>
          </div>
          <div className="example-actions">
            <button className="primary-button" onClick={submitExampleLive}>Analyze example incident</button>
            <span className="hint">Live analysis uses the SubQ API key above.</span>
          </div>
        </section>

        <section className="scale-strip">
          <div className="scale-copy">
            <div className="eyebrow">Why long context</div>
            <h2>One incident. Every signal. One request.</h2>
            <p>
              Multi-million-token windows let the model see logs, metrics and traces together instead of
              relying only on truncation or a handful of preselected snippets.
            </p>
          </div>
          <div className="scale-bars">
            <div className="scale-item"><span>Historical execution</span><b>3,728,913</b><small>input tokens processed</small></div>
            <div className="scale-item accent"><span>Historical MG02 analysis</span><b>3,895,417</b><small>input tokens processed</small></div>
            <div className="scale-item"><span>Savant context window</span><b>4,000,000</b><small>documented capacity</small></div>
          </div>
        </section>

        <div className="provenance-row">
          Historical MG02 execution:{" "}
          <button className="text-button" onClick={onRecorded}>view recorded analysis</button>
        </div>
      </main>
    </div>
  );
}

function LiveView({ request, meta, onBack }) {
  const [events, setEvents] = useState([]);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [running, setRunning] = useState(true);
  const startedRef = useRef(false);

  useEffect(() => {
    if (startedRef.current) return;
    startedRef.current = true;
    let cancelled = false;
    (async () => {
      try {
        const response = await fetch("/api/analyze", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(request),
        });
        if (!response.ok) {
          const body = await response.json().catch(() => ({}));
          throw new Error(body?.error?.message || body?.error || `Request failed (${response.status}).`);
        }
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n");
          buffer = lines.pop();
          for (const line of lines) {
            if (!line.trim()) continue;
            const event = JSON.parse(line);
            if (cancelled) return;
            setEvents((current) => [...current, event]);
            if (event.stage === "complete") setResult(event.result);
            if (event.stage === "error") setError(event.error);
          }
        }
      } catch (err) {
        if (!cancelled) setError({ category: "request_failed", message: err.message });
      } finally {
        if (!cancelled) setRunning(false);
      }
    })();
    return () => { cancelled = true; };
  }, [request]);

  const done = new Set(events.map((event) => event.stage));
  const errored = Boolean(error);
  const localTokens = events.find((event) => event.stage === "context_built")?.local_full_prompt_tokens;

  return (
    <div className="app-shell">
      <Header onHome={onBack} right={<span className="replay-pill static-label">{meta.example ? "Example analysis" : "Incident analysis"}</span>} />
      <main className="live-main">
        <button className="back-link" onClick={onBack}>← Back to investigation</button>
        <div className="live-head">
          <div>
            <div className="eyebrow">{meta.example ? "MG02 example incident" : "Your incident"}</div>
            <h1>{meta.title}</h1>
            {meta.example && <p>The example incident is running through the current analysis pipeline. Results can vary between runs.</p>}
          </div>
          <span className={`run-state ${running ? "running" : errored ? "error" : "done"}`}>
            {running ? "Running" : errored ? "Stopped" : "Completed"}
          </span>
        </div>

        <div className="live-layout">
          <section className="panel lifecycle">
            <div className="panel-title"><span>Execution lifecycle</span><span className="chip">actual events</span></div>
            <div className="stage-list">
              {STAGES.map(([key, label]) => {
                const state = done.has(key) ? "done" : running && !errored ? "pending" : "idle";
                return (
                  <div className={`stage ${state}`} key={key}>
                    <span className="stage-dot" />
                    <span>{label}</span>
                    <span className="stage-mark">{state === "done" ? "✓" : state === "pending" ? "…" : ""}</span>
                  </div>
                );
              })}
              {error && <div className="stage error"><span className="stage-dot" /><span>{errorLabel(error.category)}</span><span className="stage-mark">!</span></div>}
            </div>
            {localTokens && <div className="hint">Estimated context size: {number.format(localTokens)} tokens</div>}
          </section>

          <section className="panel live-result">
            {!result && !error && (
              <div className="waiting">
                <div className="spinner" />
                <p>Savant is processing the incident context. This page updates only when the backend reports a real stage.</p>
              </div>
            )}
            {error && (
              <div className="error-box">
                <strong>{errorLabel(error.category)}</strong>
                <p>{errorMessage(error.category)}</p>
                <details className="advanced">
                  <summary>Advanced diagnostics</summary>
                  <code>{error.category}: {error.message}</code>
                </details>
              </div>
            )}
            {result && <LiveResult result={result} />}
          </section>
        </div>

        {meta.example && (
          <div className="live-actions">
            <span className="hint">Each analysis is a new model request.</span>
          </div>
        )}
      </main>
    </div>
  );
}

function LiveResult({ result }) {
  const usage = result.provider_usage || {};
  const parsed = result.parsed || {};
  return (
    <div className="live-result-inner">
      <div className="panel-title">
        <span>Root-cause result</span>
        <span className="status-ok">{result.status === "completed" ? "Completed" : (result.status || "Unknown")}</span>
      </div>
      <div className="result-model-line">
        <span>{result.model || "SubQ Savant"}</span>
        <span className="chip">{result.reasoning_effort || "high"} reasoning</span>
        <span className="chip">Context {pct(result.context_utilization || 0, 2)} of 4M</span>
      </div>
      <div className="live-prediction">
        <div><span className="field-label">Component</span><b>{parsed.component || "Not returned"}</b></div>
        <div><span className="field-label">Reason</span><b>{parsed.reason || "Not returned"}</b></div>
        <div><span className="field-label">Timestamp (when requested)</span><b>{parsed.timestamp || "Not returned"}</b></div>
      </div>
      {result.ground_truth && (
        <div className="truth-row">
          <span>Ground truth: <b>{result.ground_truth.component}</b> / <b>{result.ground_truth.reason}</b></span>
          <span className="score-pill">{result.evaluation?.strict_exact?.toFixed(2)}</span>
        </div>
      )}
      <div className="usage-grid">
        <div><span>Input tokens</span><b>{number.format(usage.input_tokens || 0)}</b></div>
        <div><span>Cached input</span><b>{number.format(usage.cached_input_tokens || 0)}</b></div>
        <div><span>Output tokens</span><b>{number.format(usage.output_tokens || 0)}</b></div>
        <div><span>Reasoning tokens</span><b>{number.format(usage.reasoning_tokens || 0)}</b></div>
        <div><span>Total tokens</span><b>{number.format(usage.total_tokens || 0)}</b></div>
        <div><span>Processing time</span><b>{result.duration_seconds?.toFixed(3)} s</b></div>
      </div>
      <div className="answer-block">
        <span className="field-label">Final response</span>
        <pre className="mono">{result.answer}</pre>
      </div>
      <p className="hint">
        Supporting evidence is limited to the final response shown above. Reasoning-token counts are usage
        diagnostics; hidden model reasoning is not available or displayed.
      </p>
      <details className="advanced">
        <summary>Advanced diagnostics</summary>
        <div className="diag-grid">
          <span><i>Request ID</i><code>{result.response_id || "unavailable"}</code></span>
          <span><i>Model ID</i><code>{result.model || "unavailable"}</code></span>
          <span><i>Reasoning setting</i><code>{result.reasoning_effort || "unavailable"}</code></span>
          <span><i>Request attempts</i><code>{result.attempt ?? "unavailable"}</code></span>
          <span><i>Estimated context</i><code>{number.format(result.local_full_prompt_tokens || 0)} tokens</code></span>
          <span><i>Response state</i><code>{result.response_status || "unavailable"}</code></span>
        </div>
      </details>
    </div>
  );
}

function RecordedView({ onBack }) {
  const tree = spanTree(recorded.samples.trace.spans);
  const usage = recorded.usage;
  return (
    <div className="app-shell">
      <Header onHome={onBack} right={<span className="replay-pill static-label">Historical execution</span>} />
      <main className="live-main">
        <button className="back-link" onClick={onBack}>← Back to investigation</button>
        <div className="live-head">
          <div>
            <div className="eyebrow">Recorded analysis</div>
            <h1>{recorded.title}</h1>
            <p>{recorded.incident_datetime} · a previously recorded model response, shown for provenance. This is not a new request.</p>
          </div>
          <span className="run-state done">Recorded</span>
        </div>

        <div className="result-grid">
          <div className="result-card prediction">
            <div className="result-kicker">Model prediction</div>
            <div className="result-main">{recorded.prediction.component}</div>
            <div className="result-sub">{recorded.prediction.reason}</div>
          </div>
          <div className="result-card truth">
            <div className="result-kicker">Ground truth</div>
            <div className="result-main">{recorded.ground_truth.component}</div>
            <div className="result-sub">{recorded.ground_truth.reason}</div>
          </div>
          <div className="result-card score-card">
            <div className="result-kicker">RCA evaluation</div>
            <div className="result-main">{recorded.score.toFixed(2)}</div>
            <div className="result-sub">all requested elements matched</div>
          </div>
        </div>

        <div className="live-layout">
          <section className="panel">
            <div className="panel-title"><span>Token usage</span><span className="chip">historical</span></div>
            <div className="usage-grid">
              <div><span>Input tokens</span><b>{number.format(usage.input_tokens)}</b></div>
              <div><span>Cached input</span><b>{number.format(usage.cached_input_tokens)}</b></div>
              <div><span>Output tokens</span><b>{number.format(usage.output_tokens)}</b></div>
              <div><span>Reasoning tokens</span><b>{number.format(usage.reasoning_tokens)}</b></div>
              <div><span>Total tokens</span><b>{number.format(usage.total_tokens)}</b></div>
              <div><span>Processing time</span><b>{recorded.duration_seconds.toFixed(3)} s</b></div>
            </div>
            <details className="advanced">
              <summary>Advanced diagnostics</summary>
              <div className="diag-grid">
                <span><i>Request ID</i><code>{recorded.response_id}</code></span>
                <span><i>Model ID</i><code>{recorded.model}</code></span>
                <span><i>Reasoning setting</i><code>{recorded.reasoning_effort}</code></span>
                <span><i>Estimated context</i><code>{number.format(recorded.local_full_prompt_tokens)} tokens</code></span>
                <span><i>Request fingerprint</i><code>{recorded.prompt_sha256.slice(0, 24)}…</code></span>
              </div>
            </details>
          </section>

          <section className="panel">
            <div className="panel-title"><span>Telemetry analyzed</span><span className="chip">30-minute window</span></div>
            <div className="usage-grid">
              <div><span>Logs</span><b>{number.format(recorded.telemetry.log_records)}</b></div>
              <div><span>Metric records</span><b>{number.format(recorded.telemetry.metric_records)}</b></div>
              <div><span>KPI identifiers</span><b>{number.format(recorded.telemetry.kpi_count)}</b></div>
              <div><span>Trace IDs</span><b>{number.format(recorded.telemetry.trace_ids)}</b></div>
              <div><span>Trace spans</span><b>{number.format(recorded.telemetry.trace_spans)}</b></div>
              <div><span>Context utilization</span><b>{pct(usage.input_tokens / 4000000, 2)}</b></div>
            </div>
            <div className="eval-columns recorded-eval">
              <div><span className="field-label">Strict</span><p>{recorded.evaluation.strict_exact.toFixed(2)}</p></div>
              <div><span className="field-label">Fractional</span><p>{recorded.evaluation.mean_fractional.toFixed(2)}</p></div>
              <div><span className="field-label">At least one</span><p>{recorded.evaluation.at_least_one.toFixed(2)}</p></div>
            </div>
          </section>
        </div>

        <section className="panel recorded-samples">
          <div className="panel-title"><span>Representative records</span><span className="chip">from the recorded context</span></div>
          <div className="record-list">
            {recorded.samples.logs.slice(0, 5).map((line, index) => {
              const split = line.indexOf(",");
              return (
                <div className="record" key={index}>
                  <span className="record-index">{String(index + 1).padStart(2, "0")}</span>
                  <span className="mono timestamp">{line.slice(0, split)}</span>
                  <span className="mono record-content">{line.slice(split + 1)}</span>
                </div>
              );
            })}
          </div>
          <div className="recorded-trace">
            <div className="trace-id mono">trace_id: {recorded.samples.trace.trace_id}</div>
            {tree.slice(0, 8).map((span) => (
              <div className="span-row" key={span.span_id} style={{ "--depth": span.depth }}>
                <span className="span-branch">{span.depth ? "└─" : "◆"}</span>
                <span className="mono span-name">{span.span_id}</span>
                <span className="span-component">{span.cmdb_id}</span>
                <span className="mono span-duration">{span.duration} ms</span>
              </div>
            ))}
          </div>
        </section>
      </main>
    </div>
  );
}

export default function ProductApp() {
  const [view, setView] = useState({ name: "home" });
  return useMemo(() => {
    if (view.name === "recorded") {
      return <RecordedView onBack={() => setView({ name: "home" })} />;
    }
    if (view.name === "live") {
      return (
        <LiveView
          request={view.request}
          meta={view.meta}
          onBack={() => setView({ name: "home" })}
        />
      );
    }
    return (
      <Home
        onLive={(request, meta) => setView({ name: "live", request, meta })}
        onRecorded={() => setView({ name: "recorded" })}
      />
    );
  }, [view]);
}
