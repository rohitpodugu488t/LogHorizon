# LogHorizon: 3M-Token Un-Sampled Telemetry Root-Cause Analyzer

A single-pass microservice incident root-cause analysis pipeline powered by **SubQ Savant 1.4** (`subq-savant-1.4`) via SubQ's streaming Responses API, built on top of the MIT-licensed OpenRCA telemetry evaluation framework.

## How SubQ Savant 1.4 Is Used
1. **SubQ Responses API & Streaming Adapter (`rca/api_router.py`):** Connects directly to `subq-savant-1.4` at `https://subq.ai` using `client.responses.create(..., stream=True)` and `reasoning={"effort": "medium"}` to process multi-megabyte telemetry payloads without timeout drops.
2. **Un-Sampled 3.04M-Token Ingestion (`rca/run_sampling_balanced.py`):** Removes the 28-KPI short-context cap and log/metric downsampling so Savant ingests **100% of system metrics (all 352 KPIs)**, raw logs, and distributed traces simultaneously—scaling up to **3,043,400 tokens** in a single pass where 1M-token frontier models overflow.
3. **Saved Evaluation Artifacts (`test/result/Bank/`):** Reproducible inference outputs and token counts across Bank incident windows.

## Setup
```powershell
cp config.example.json config.json
# Add your SubQ API key in config.json
python -m rca.run_sampling_balanced --dataset Bank --start_idx 0 --end_idx 0 --sample_interval 5 --mode direct
```
