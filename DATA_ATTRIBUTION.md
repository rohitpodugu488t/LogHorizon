# Data Attribution and Licensing

This notice applies to telemetry and telemetry-derived material from the **OpenRCA** benchmark. It is separate from, and does not modify, the software license in [`LICENSE`](LICENSE).

## OpenRCA telemetry

- **Source:** OpenRCA: *Can Large Language Models Locate the Root Cause of Software Failures?* (Xu et al., ICLR 2025)
- **Paper:** https://openreview.net/forum?id=M4qNIzQYpd
- **Code repository:** https://github.com/microsoft/OpenRCA
- **Data license:** Creative Commons Attribution-NonCommercial 4.0 International (**CC BY-NC 4.0**)
- **License text:** https://creativecommons.org/licenses/by-nc/4.0/

The OpenRCA telemetry and any copied, selected, transformed, serialized or rendered versions of it are distributed for **non-commercial research and demonstration** under CC BY-NC 4.0. Attribution is to the OpenRCA authors and dataset release.

**No commercial use or commercial redistribution permission is claimed.** The root `LICENSE` is an MIT software license and does **not** relicense dataset-derived telemetry.

## Material covered

| Path | Relationship to OpenRCA telemetry |
|---|---|
| `dataset/` | Original Bank telemetry (not committed) |
| `test/` | Local prompts, logs, result CSVs and derived artifacts (not committed) |
| `demo_input_row*/` | Incident-window CSV extracts (excluded from Git) |
| `demo/public/artifacts/mg02_request.txt` | Serialized request derived from the MG02 incident |
| `demo/src/data/mg02_replay.json` | Counts, metadata and representative records derived from the MG02 incident |
| `demo/src/data/recorded_view.json` | Product-facing subset of the MG02 replay data |
| `demo/src/data/example_summary.json` | Scalar summary derived from MG02 usage and evaluation |
| `demo/screenshots/` | Rendered screenshots/GIF containing telemetry-derived interface text |

The transformations are selection, serialization, anonymization of demo identifiers and rendering. They do not add a new license or grant additional rights.

## Software

The MIT license in [`LICENSE`](LICENSE) applies to the repository's software code only. It does not apply to OpenRCA telemetry or to the derived material listed above.
