# LogHorizon

### Understand the whole incident. Find the root cause.

LogHorizon is an AI-powered, long-context root-cause analysis system for microservice incidents. It brings logs, metrics and distributed traces from one incident window into a single preserved context and asks **SubQ Savant 1.4** to identify the root-cause component, the fault reason, and the occurrence time when the task requires it.

![LogHorizon investigation home](demo/screenshots/01-home.png)

## Project overview

Microservice failures rarely leave their evidence in one place. A latency spike in a trace may only make sense next to a log burst, a pod metric, and the parent-child call relationships around the same time. Pipelines built for short context must truncate that evidence or retrieve a small subset before the model ever sees it.

LogHorizon takes the long-context route: normalize the incident window, preserve the records and relationships that are available, and give Savant the broader incident context in one request. The model can then reason across services, timestamps and telemetry types instead of treating each signal in isolation.

The included demo supports two flows:

1. **Investigate your issue** — describe an incident, set its UTC+8 window, upload log/metric/trace CSVs, enter a model API key, and run a live analysis.
2. **Explore an example incident** — analyze the MG02 packet-loss example from the OpenRCA Bank dataset. The example button sends a fresh model request; it does not return a saved response.

## Product demo

| Investigation | Incident form |
|---|---|
| ![Home](demo/screenshots/01-home.png) | ![Incident form](demo/screenshots/02-investigation-form.png) |

| Example incident | Mobile |
|---|---|
| ![Example incident](demo/screenshots/03-example-card.png) | ![Mobile home](demo/screenshots/08-home-mobile.png) |

![Animated product walkthrough](demo/screenshots/loghorizon-demo.gif)

The visitor journey is:

1. Describe the incident or choose the included example.
2. Provide telemetry and an API key.
3. Submit a live analysis request.
4. Follow the real ingestion and context-preparation stages.
5. Receive a root-cause prediction.
6. Inspect the answer, token usage, processing time, and evaluation when ground truth is available.

### Run from a terminal

```powershell
# from the repository root
cd demo
npm install
npm run build
cd ..

python demo/server/app.py --host 127.0.0.1 --port 8000
# open http://127.0.0.1:8000
```

For frontend development with hot reload:

```powershell
# terminal 1
python demo/server/app.py --port 8000

# terminal 2
cd demo
npm run dev
```

The backend serves the production build directly; the Vite dev server proxies `/api` to it during development.

### Research CLI

The original terminal workflow is still available for running the research pipeline directly:

```powershell
cp config.example.json config.json
# Add your SubQ API key in config.json (or set $env:SUBQ_API_KEY)
python -m rca.run_sampling_balanced --dataset Bank --start_idx 0 --end_idx 0 --sample_interval 5 --mode direct
```

The OpenRCA telemetry must already be present under `dataset/`. Predictions, prompts and monitor logs are written under `test/result/` and `test/monitor/`.

## Why long context

An isolated log line or metric spike is often ambiguous. Its meaning improves when it can be compared with:

- the same service’s behaviour before and after,
- related services in the call path,
- trace parent-child relationships,
- and the timestamp alignment of all three telemetry types.

Selective retrieval is useful, but it can omit the one relationship that explains the failure. LogHorizon’s architectural bet is that incident-wide context gives Savant a better opportunity to weigh distributed evidence together.

Provider-confirmed long-context executions:

| Historical execution | Input tokens processed |
|---|---:|
| Long-context analysis | **3,728,913** |
| MG02 packet-loss analysis | **3,895,417** |
| Savant documented context | 4,000,000 |

These are historical provider measurements. A visitor’s new request produces its own usage, which the interface displays separately. No matched retrieval baseline has been run, so LogHorizon does not claim a measured accuracy advantage over retrieval approaches.

## Architecture

```text
Telemetry sources
  logs · metrics · traces
        │
        ▼
Incident-scoped ingestion
  one date partition · half-open 30-minute window · chunked CSV reads
        │
        ▼
Normalization and serialization
  timestamp units · component identity · resource/KPI identity · trace relationships
        │
        ▼
Large-context construction
  issue + candidate space + preserved telemetry
        │
        ▼
SubQ Savant 1.4 · Responses API
  streaming lifecycle · usage · diagnostics · bounded retries
        │
        ▼
RCA response parsing
  component · reason · occurrence time
        │
        ▼
Evaluation and results interface
  strict · fractional · at-least-one metrics
```

The demo backend mediates live requests. The research pipeline lives in `main/` and `rca/`; demo-specific code is isolated in `demo/`.

## SubQ Savant integration

`rca/api_router.py` uses the OpenAI-compatible SubQ Responses API at `https://api.subq.ai/v1`:

- versioned model ID `subq-savant-1.4`,
- reasoning effort `low`, `high` or `max` (`high` by default),
- streaming event handling for text, refusals and terminal states,
- provider usage capture: input, cached input, output, reasoning and total tokens,
- bounded pre-stream retries with exponential backoff and SDK retries disabled,
- explicit handling of refusals, incomplete responses, failures, interruptions, empty answers and unsupported tool calls.

Savant always samples at temperature 1; temperature is not exposed as a tunable product setting.

SubQ Savant 1.4 is the default and recommended provider. The demo also accepts an OpenAI-compatible endpoint when you supply its base URL and model ID.

## Engineering and evaluation

**Memory-efficient ingestion.** Incident-scoped, chunked loading reduced peak memory from **3,544.7 MB** to **381.7 MB**, an **89.2% reduction**, while producing byte-identical serialized telemetry in the verified comparison.

**Dataset and evaluator validation.** The local Bank subset contains 136 incidents, 26.4 GB and **248,043,589 telemetry rows**, with 14 root-cause components and 8 reasons. The local evaluator is byte-identical to the official OpenRCA source, and **66 saved predictions** were independently re-scored with zero discrepancies.

**Test coverage.** **128** research regression tests and **12** demo tests (6 replay-data, 6 backend), all passing.

**Selected demo incident.** The MG02 packet-loss example is reported separately: its recorded execution processed **3,895,417 input tokens**, produced **MG02 / network packet loss**, and received a strict score of **1.0**. A fresh live request may differ.

Metric names used here:

- `strict_exact_accuracy` = fraction of cases where every requested element matches.
- `mean_fractional_score` = mean of matched elements divided by requested elements.
- `at_least_one_partial_accuracy` = fraction of cases with at least one requested element correct.

The paper’s “Partial” metric means at least one element correct; the official reporting code’s partial display is the mean fractional score. They are not interchangeable.

## Setup and usage

Requirements: Python 3.11+ (tested on Python 3.14, Windows) and Node 22+ for the demo UI.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Download the OpenRCA telemetry from the Google Drive link in `dataset/README.md` and place it under `dataset/` in the OpenRCA layout.

Build and run the demo:

```powershell
cd demo
npm install
npm run build
cd ..
python demo/server/app.py --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`.

Development mode:

```powershell
python demo/server/app.py --port 8000
cd demo
npm run dev
```

The Vite dev server proxies `/api` to the Python backend.

### API key configuration

For the demo, enter your key in the browser form. The backend keeps it in memory for one request, passes it to the inference adapter, and discards it. It is never written to local storage, session storage, cookies, files, logs or response payloads.

For research CLI runs, set:

```powershell
$env:SUBQ_API_KEY = "your-subq-api-key"
```

or add the key to the gitignored `config.json`.

### Investigating your own incident

1. Describe the issue and optionally name the affected service.
2. Choose a 30-minute window aligned to the half-hour, in UTC+8.
3. Upload matching log, metric and/or trace CSVs.
4. Enter the key and select the provider configuration.
5. Select **Analyze incident**.

The result view shows the RCA fields, input/output/reasoning/cached/total tokens, context utilization, processing time, and the final response. Request identifiers and low-level diagnostics sit behind **Advanced diagnostics**.

### Running a fresh analysis of the included example

Select **Analyze example incident**, enter an API key, and submit. This sends a new request using the MG02 example context. It is not a replay of the recorded answer, and a new run may produce a different result.

## Project structure

```text
main/      OpenRCA task generation and evaluation
rca/       Telemetry processing, serialization and SubQ adapter
dataset/   OpenRCA dataset layout (telemetry not bundled)
demo/      Replay-first React UI, live-analysis backend and assets
tests/     Research regression tests
docs/      Inherited OpenRCA documentation site
```

## License

The repository’s software code is MIT-licensed, inherited from Microsoft’s OpenRCA project. The MIT license does **not** relicense OpenRCA-derived telemetry or the bundled data fixtures.

OpenRCA telemetry and its derived demo material are attributed to the OpenRCA authors (Xu et al., ICLR 2025) and are provided for non-commercial research and demonstration under **CC BY-NC 4.0**. No commercial redistribution permission is claimed. See [`DATA_ATTRIBUTION.md`](DATA_ATTRIBUTION.md) for the full data notice and the list of covered artifacts. No API keys or private configuration are included.

## Credits

- **SubQ** and **SubQ Savant 1.4** for long-context inference.
- **OpenRCA** (Microsoft, ICLR 2025) for the benchmark, dataset and evaluation framework.
- The OpenRCA authors: Junjielong Xu, Qinan Zhang, Zhiqing Zhong, Shilin He, Chaoyun Zhang, Qingwei Lin, Dan Pei, Pinjia He, Dongmei Zhang and Qi Zhang.
