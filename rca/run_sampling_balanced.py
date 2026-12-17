import os
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)
import pandas as pd
import argparse
import math
from datetime import datetime, timedelta, timezone
from loguru import logger
from copy import deepcopy

from rca.baseline.direct_lm import DirectLM
from rca.baseline.cot_lm import CoTLM
from main.evaluate import evaluate
from time import time
from rca.api_router import configs

import tiktoken

WINDOW_SECONDS = 1800
_TELEMETRY_TIMEZONE = timezone(timedelta(hours=8))
_DATASET_PATHS = {
    "Telecom": "Telecom",
    "Bank": "Bank",
    "Market/cloudbed-1": "Market/cloudbed-1",
    "Market/cloudbed-2": "Market/cloudbed-2",
}


def _normalize_timestamp(value):
    """Normalize epoch timestamps expressed in seconds, ms, us or ns to seconds."""
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Non-numeric timestamp: {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"Non-finite timestamp: {value!r}")
    while abs(number) >= 1e11:
        number /= 1000.0
    return int(number) if number.is_integer() else number


def _window_bounds(target_timestamp):
    """Return the half-open [start, end) 30-minute window containing a timestamp."""
    target = int(target_timestamp)
    start = target - target % WINDOW_SECONDS
    return start, start + WINDOW_SECONDS


def _telemetry_token_count(period_data, tokenizer):
    return sum(len(tokenizer.encode(data)) for data in period_data.values())


def _run_paths(args, uid):
    """Build run output paths from an explicit run id (no module global state)."""
    model_name = configs["MODEL"].split("/")[-1]
    profile = getattr(args, "serialization", "e0")
    suffix = "" if profile == "e0" else f"_{profile}"
    eval_file = f"test/result/{args.dataset}/balanced_{args.tag}_{args.mode}{suffix}-{model_name}.csv"
    obs_path = f"test/monitor/{args.dataset}/balanced_{args.tag}_{args.mode}{suffix}-{model_name}"
    return eval_file, obs_path, f"{obs_path}/{uid}"


def _write_prompt_file(path, prompt, prediction):
    """Write the prompt and prediction as explicit UTF-8 on every platform."""
    with open(path, "w", encoding="utf-8") as f:
        for p in prompt:
            f.write(str(p["content"]))
        f.write("\n\n")
        f.write(str(prediction))


def _accumulate_row_score(scores, nums, catalog, sample_scores):
    """Add the best score of one incident once; ignore rows with no successful sample."""
    if not sample_scores:
        return False
    best_score = max(sample_scores)
    scores[catalog] += best_score
    scores["total"] += best_score
    nums[catalog] += 1
    nums["total"] += 1
    return True


def _format_trace_spans(trace_dfs, traceid_field_name, timestamp_field):
    """Serialize spans grouped by trace ID, preserving every span given."""
    extracted_data = ""
    for trace_id, trace_df in trace_dfs.groupby(traceid_field_name, sort=False):
        resource_name = f'{trace_id}'
        trace_df = trace_df.copy()
        numeric_fields = trace_df.select_dtypes(include="number").columns
        trace_df[numeric_fields] = trace_df[numeric_fields].round(2)
        trace_df = trace_df.drop(columns=[traceid_field_name, timestamp_field])
        if trace_df.empty:
            extracted_data = extracted_data + f'Trace ID: {resource_name}\n```\n' + "DATA NOT AVAILABLE\n```\n"
        else:
            data = trace_df.astype(str).agg(','.join, axis=1)
            extracted_data = extracted_data + f'Trace ID: {resource_name}\n```\n'  + '\n'.join(data) + '\n```\n'
    return extracted_data


def cache_df_dict(dataset_name:str):

    df_dict = dict()
    
    if dataset_name == "Telecom":
        from rca.baseline.oracle_kpis import kpi_Telecom_len
        selected_kpi_len = kpi_Telecom_len
        
        example_df_dict = {
            "metric": [],
            "trace": [],
        }
        dataset_path = "Telecom"
        
        import rca.baseline.rca_agent.prompt.basic_prompt_Telecom as bp
        cand = bp.cand
        
    elif dataset_name == "Bank":
        from rca.baseline.oracle_kpis import kpi_Bank_len
        selected_kpi_len = kpi_Bank_len
        
        example_df_dict = {
            "log": [],
            "metric": [],
            "trace": [],
        }
        dataset_path = "Bank"

        import rca.baseline.rca_agent.prompt.basic_prompt_Bank as bp
        cand = bp.cand
        
    elif dataset_name == "Market/cloudbed-1":
        from rca.baseline.oracle_kpis import kpi_Market_len
        selected_kpi_len = kpi_Market_len
        
        example_df_dict = {
            "log": [],
            "metric": [],
            "trace": [],
        }
        dataset_path = "Market/cloudbed-1"

        import rca.baseline.rca_agent.prompt.basic_prompt_Market as bp
        cand = bp.cand
        
    elif dataset_name == "Market/cloudbed-2":
        from rca.baseline.oracle_kpis import kpi_Market_len
        selected_kpi_len = kpi_Market_len
        
        example_df_dict = {
            "log": [],
            "metric": [],
            "trace": [],
        }
        dataset_path = "Market/cloudbed-2"

        import rca.baseline.rca_agent.prompt.basic_prompt_Market as bp
        cand = bp.cand
        
    for day_time in sorted(os.listdir(f"dataset/{dataset_path}/telemetry/")):
        if day_time == '.DS_Store':
                continue
        if day_time not in df_dict:
            df_dict[day_time] = deepcopy(example_df_dict)
            
        for data_type in sorted(os.listdir(f"dataset/{dataset_path}/telemetry/{day_time}")):
            if data_type == '.DS_Store':
                continue
            for fname in sorted(os.listdir(f"dataset/{dataset_path}/telemetry/{day_time}/{data_type}")):
                t0 = time()
                cur_df = pd.read_csv(f"dataset/{dataset_path}/telemetry/{day_time}/{data_type}/{fname}")
                t1 = time()
                logger.debug(f"{round(t1-t0,1)} seconds for reading {fname}")
                
                #preprocess
                cur_df = cur_df.reset_index()
                if "timestamp" in cur_df.columns:
                    col = "timestamp"
                elif "startTime" in cur_df.columns:
                    col = "startTime"
                else:
                    logger.error("There is no 'startTime' or 'timestamp' indicating the timestamp of the data entries")
                    raise IndexError
                cur_df[col] = cur_df[col].map(_normalize_timestamp)
                t2 = time()
                logger.debug(f"{round(t2-t1, 1)} seconds for prerpocessing DataFrame")
                if cur_df.empty:
                    logger.warning(f"{fname} is empty")
                else:
                    df_dict[day_time][data_type].append((fname, cur_df))
                
    return df_dict, selected_kpi_len, cand


def _dataset_telemetry_root(dataset_name: str) -> str:
    try:
        dataset_path = _DATASET_PATHS[dataset_name]
    except KeyError as exc:
        raise ValueError(f"Unsupported dataset: {dataset_name!r}") from exc
    return os.path.join("dataset", dataset_path, "telemetry")


def _incident_date(target_timestamp: int, date_time=None) -> str:
    if date_time:
        return str(date_time).replace("-", "_")
    return datetime.fromtimestamp(int(target_timestamp), _TELEMETRY_TIMEZONE).strftime("%Y_%m_%d")


def _read_window_file(path: str, start_timestamp: int, end_timestamp: int, chunksize: int):
    """Read one CSV in chunks and retain only rows in [start, end).

    Returns None for a file with no data rows (matching cache_df_dict, which
    skips empty files), or an empty DataFrame with the file's columns when the
    file has rows but none fall in the window.
    """
    pieces = []
    columns = None
    rows_read = 0
    if os.path.getsize(path) == 0:
        return None
    for chunk in pd.read_csv(path, chunksize=chunksize):
        rows_read += len(chunk)
        if columns is None:
            columns = list(chunk.columns)
        if "timestamp" in chunk.columns:
            col = "timestamp"
        elif "startTime" in chunk.columns:
            col = "startTime"
        else:
            raise IndexError(
                f"There is no 'startTime' or 'timestamp' in {path}"
            )
        chunk[col] = chunk[col].map(_normalize_timestamp)
        selected = chunk[(chunk[col] >= start_timestamp) & (chunk[col] < end_timestamp)]
        if not selected.empty:
            pieces.append(selected)

    if rows_read == 0:
        return None
    if columns is None:
        columns = list(pd.read_csv(path, nrows=0).columns)
    if pieces:
        # One concatenation at the end; the list contains only window rows.
        return pd.concat(pieces, ignore_index=True)
    return pd.DataFrame(columns=columns)


def load_incident_dataframes(dataset_name: str, target_timestamp: int,
                             date_time=None, chunksize: int = 500_000) -> dict:
    """Load only the telemetry needed for one 30-minute incident window.

    Only the incident's date partition is read. Each CSV is streamed in chunks
    and filtered to [window_start, window_end), so memory scales with the
    selected window rather than the whole dataset.
    """
    if chunksize <= 0:
        raise ValueError("chunksize must be positive")

    telemetry_root = _dataset_telemetry_root(dataset_name)
    day = _incident_date(target_timestamp, date_time)
    day_path = os.path.join(telemetry_root, day)
    if not os.path.isdir(day_path):
        raise FileNotFoundError(
            f"No telemetry partition for incident date {day!r}: {day_path}"
        )

    start_timestamp, end_timestamp = _window_bounds(target_timestamp)
    required_types = ("metric", "trace") if dataset_name == "Telecom" else ("log", "metric", "trace")
    incident_data = {"log": [], "metric": [], "trace": []}

    for data_type in required_types:
        type_path = os.path.join(day_path, data_type)
        if not os.path.isdir(type_path):
            continue
        for fname in sorted(os.listdir(type_path)):
            if fname == ".DS_Store":
                continue
            file_path = os.path.join(type_path, fname)
            if not os.path.isfile(file_path):
                continue
            window_df = _read_window_file(file_path, start_timestamp, end_timestamp, chunksize)
            if window_df is not None:
                incident_data[data_type].append((fname, window_df))

    logger.info(
        f"Loaded incident window {day} [{start_timestamp}, {end_timestamp}): "
        f"{len(incident_data['log'])} log, {len(incident_data['metric'])} metric, "
        f"{len(incident_data['trace'])} trace files"
    )
    return incident_data


def extract_period_data(df_list:list, data_type:str, target_timestamp:int, sample_interval=60, selected_kpi=None) -> tuple:

    if data_type not in {"log", "trace", "metric"}:
        raise ValueError(f"Unsupported data type: {data_type!r}")
    if sample_interval <= 0:
        raise ValueError("sample_interval must be positive")
    if selected_kpi is None:
        selected_kpi = set()

    logger.debug(f"Extracting {data_type} data ...")

    start_timestamp, end_timestamp = _window_bounds(target_timestamp)
    extracted_data = ""
    for fname, df_file in df_list:

        
        
        if "timestamp" in df_file.columns:
            col = "timestamp"
        elif "startTime" in df_file.columns:
            col = "startTime"
        else:
            logger.error("There is no 'startTime' or 'timestamp' indicating the timestamp of the data entries")
            raise IndexError
                
        t1 = time()
        # Half-open window: a record exactly at the end belongs to the next window.
        filtered_df = df_file[(df_file[col] >= start_timestamp) & (df_file[col] < end_timestamp)]
        filtered_df = filtered_df.drop(columns=["index"], errors="ignore")
        filtered_df = filtered_df.sort_values(col, kind="mergesort")
        
        t2 = time()
        logger.debug(f"{round(t2-t1,1)} seconds for filtering 30 min data")

        if data_type == "log":
            for auxiliary in ("log_id", "cmdb_id", "log_name"):
                if auxiliary in filtered_df.columns:
                    filtered_df = filtered_df.drop(columns=[auxiliary])
            schema = filtered_df.columns
            extracted_data = extracted_data + f'\n\n#### {fname}'
            extracted_data = extracted_data + f' Schema: '  + ','.join(schema) + '\n'
            if filtered_df.empty:
                extracted_data = extracted_data + "DATA NOT AVAILABLE\n"
            else:
                data = filtered_df.astype(str).agg(','.join, axis=1)
                extracted_data = extracted_data + '\n'.join(data) + '\n'
        elif data_type == "trace":
            opt_traceid_field_name = ["traceId", "trace_id"]
            traceid_field_name = None
            for opt_name in opt_traceid_field_name:
                if opt_name in df_file.columns:
                    traceid_field_name = opt_name
            if traceid_field_name==None:
                logger.error("There is no 'traceId' or 'trace_id' indicating the trace_id of the data entries")
                raise IndexError
            opt_spanid_field_name = ["id", "span_id"]
            spanid_field_name = None
            for opt_name in opt_spanid_field_name:
                if opt_name in df_file.columns:
                    spanid_field_name = opt_name
            if spanid_field_name==None:
                logger.error("There is no 'id' or 'span_id' indicating the span_id of the data entries")
                raise IndexError
            opt_parent_field_name = ["pid", "parent_id", "parent_span"]
            parent_field_name = None
            for opt_name in opt_parent_field_name:
                if opt_name in df_file.columns:
                    parent_field_name = opt_name
            if parent_field_name==None:
                logger.error("There is no 'pid' or 'parent_id' indicating the parent_id of the data entries")
                raise IndexError
            opt_duration_field_name = ["elapsedTime", "duration"]
            duration_field_name = None
            for opt_name in opt_duration_field_name:
                if opt_name in df_file.columns:
                    duration_field_name = opt_name
            if duration_field_name==None:
                logger.error("There is no 'elapsedTime' or 'duration' indicating the duration of the data entries")
                raise IndexError

            required_columns = [col, traceid_field_name, spanid_field_name,
                                parent_field_name, duration_field_name, "cmdb_id"]
            missing_columns = [name for name in required_columns if name not in filtered_df.columns]
            if missing_columns:
                logger.error(f"Missing trace columns: {missing_columns}")
                raise IndexError

            filtered_df = filtered_df[required_columns]
            schema = filtered_df.columns
            schema = schema.drop([traceid_field_name])
            extracted_data = extracted_data + f'\n\n#### {fname}'
            extracted_data = extracted_data + f' Schema: '  + ','.join([s for s in schema if s != col]) + '\n'
            if filtered_df.empty:
                extracted_data = extracted_data + "DATA NOT AVAILABLE\n"
                continue

            # Keep one span per sample interval to choose trace IDs, then keep
            # every span belonging to those traces so call relationships stay intact.
            resampled_df = filtered_df.groupby(filtered_df[col] // sample_interval, sort=True).first()
            trace_ids = resampled_df[traceid_field_name].drop_duplicates()
            trace_dfs = filtered_df[filtered_df[traceid_field_name].isin(trace_ids)]
            extracted_data = extracted_data + _format_trace_spans(trace_dfs, traceid_field_name, col)
            t3 = time()
            logger.debug(f"{round(t2-t1,1)} seconds for extracting trace data")
        elif data_type == "metric":
            opt_kpi_field_name = ["name", "kpi_name", "serviceName", "tc", "service"]
            kpi_field_name = None
            for opt_name in opt_kpi_field_name:
                if opt_name in df_file.columns:
                    kpi_field_name = opt_name
                    break
            if kpi_field_name==None:
                logger.error("There is no 'name' or 'serviceName' indicating the kpi_name of the data entries")
                raise IndexError

            for k in filtered_df[kpi_field_name].drop_duplicates():
                selected_kpi.add(k)

            if 'cmdb_id' not in filtered_df.columns:
                filtered_df = filtered_df.assign(
                    resource_name=filtered_df[kpi_field_name].astype(str)
                )
            else:
                filtered_df = filtered_df.assign(
                    resource_name=filtered_df["cmdb_id"].astype(str) + "_" + filtered_df[kpi_field_name].astype(str)
                )
            drop_columns = [name for name in ("cmdb_id", kpi_field_name, "itemid", "bomc_id")
                            if name in filtered_df.columns]
            filtered_df = filtered_df.drop(columns=drop_columns)
            schema = [name for name in filtered_df.columns if name not in ("resource_name", col)]
            extracted_data = extracted_data + f'\n\n#### {fname}'
            extracted_data = extracted_data + f' Schema: '  + ','.join(schema) + '\n'
            if filtered_df.empty:
                extracted_data = extracted_data + "DATA NOT AVAILABLE\n"
                continue

            resource_grouped_df = filtered_df.groupby("resource_name", sort=True)
            for resource_name, resource_df in resource_grouped_df:
                resampled_df = resource_df.copy()
                numeric_fields = resampled_df.select_dtypes(include="number").columns
                resampled_df[numeric_fields] = resampled_df[numeric_fields].round(2)
                resampled_df = resampled_df.drop(columns=["resource_name", col], errors="ignore")
                if resampled_df.empty:
                    extracted_data = extracted_data + f'{resource_name}\n```\n' + "DATA NOT AVAILABLE\n```\n"
                else:
                    data = resampled_df.astype(str).agg(','.join, axis=1)
                    extracted_data = extracted_data + f'{resource_name}\n```\n'  + '\n'.join(data) + '\n```\n'

            t3 = time()
            logger.debug(f"{round(t3-t2,1)} seconds for selecting metric data")
    if not extracted_data:
        extracted_data = "DATA NOT AVAILABLE\n"
    return extracted_data, selected_kpi


E1_TIMESTAMP_NOTE = (
    "# timestamp_s: Unix epoch seconds (UTC); local time = timestamp_s + 28800 "
    "(Asia/Shanghai, UTC+8)\n"
)


def _window_frame(df_file, target_timestamp):
    """Filter one file to the half-open incident window and sort chronologically."""
    if "timestamp" in df_file.columns:
        col = "timestamp"
    elif "startTime" in df_file.columns:
        col = "startTime"
    else:
        raise IndexError("There is no 'startTime' or 'timestamp' indicating the timestamp of the data entries")
    start_timestamp, end_timestamp = _window_bounds(target_timestamp)
    frame = df_file[(df_file[col] >= start_timestamp) & (df_file[col] < end_timestamp)]
    frame = frame.drop(columns=["index"], errors="ignore")
    return frame.sort_values(col, kind="mergesort"), col


def _e1_section(fname, frame, columns, header):
    text = f"\n\n#### {fname}\n{E1_TIMESTAMP_NOTE}{header}"
    if frame.empty:
        return text + "DATA NOT AVAILABLE\n"
    return text + frame[columns].to_csv(index=False, lineterminator="\n")


def extract_period_data_e1(df_list: list, data_type: str, target_timestamp: int,
                           sample_interval=60, selected_kpi=None) -> tuple:
    """E1 profile: same records and selection as E0, with identity/time preserved.

    This is a separate experimental serializer. The E0 function above is not
    modified, so existing prompts remain reproducible.
    """
    if data_type not in {"log", "trace", "metric"}:
        raise ValueError(f"Unsupported data type: {data_type!r}")
    if sample_interval <= 0:
        raise ValueError("sample_interval must be positive")
    if selected_kpi is None:
        selected_kpi = set()

    extracted_data = ""
    for fname, df_file in df_list:
        frame, col = _window_frame(df_file, target_timestamp)

        if data_type == "log":
            if "value" not in frame.columns:
                raise IndexError(f"Missing 'value' column in {fname}")
            columns = [col] + [name for name in ("cmdb_id", "log_name", "log_id", "value")
                               if name in frame.columns]
            header = f"# columns: {','.join(columns)}\n"
            extracted_data += _e1_section(fname, frame, columns, header)

        elif data_type == "metric":
            opt_kpi_field_name = ["name", "kpi_name", "serviceName", "tc", "service"]
            kpi_field_name = next(
                (name for name in opt_kpi_field_name if name in df_file.columns), None
            )
            if kpi_field_name is None:
                raise IndexError("There is no 'name' or 'serviceName' indicating the kpi_name of the data entries")

            for kpi in frame[kpi_field_name].drop_duplicates():
                selected_kpi.add(kpi)

            if kpi_field_name in ("tc", "service", "serviceName"):
                identity = [kpi_field_name]
                meaning = (f"# resource identity: {kpi_field_name}; "
                           "remaining numeric columns are KPI values\n")
            else:
                identity = ([name for name in ("cmdb_id",) if name in frame.columns]
                            + [kpi_field_name])
                meaning = "# resource identity: cmdb_id + kpi_name\n"
            columns = [col] + identity + [
                name for name in frame.columns if name not in set([col] + identity)
            ]
            header = meaning + f"# columns: {','.join(columns)}\n"
            extracted_data += _e1_section(fname, frame, columns, header)

        elif data_type == "trace":
            field_options = {
                "trace_id": ["traceId", "trace_id"],
                "span_id": ["id", "span_id"],
                "parent_id": ["pid", "parent_id", "parent_span"],
                "duration": ["elapsedTime", "duration"],
            }
            fields = {}
            for role, options in field_options.items():
                fields[role] = next((name for name in options if name in df_file.columns), None)
                if fields[role] is None:
                    raise IndexError(f"Missing trace field {role!r} in {fname}")

            required = [col, fields["trace_id"], fields["span_id"],
                        fields["parent_id"], fields["duration"], "cmdb_id"]
            missing = [name for name in required if name not in frame.columns]
            if missing:
                raise IndexError(f"Missing trace columns {missing} in {fname}")
            frame = frame[required]
            header = f"# columns: {','.join(required)}\n"
            if frame.empty:
                extracted_data += f"\n\n#### {fname}\n{E1_TIMESTAMP_NOTE}{header}DATA NOT AVAILABLE\n"
                continue

            # Same trace-ID selection policy as E0: one span per interval,
            # then every span of the selected traces.
            resampled = frame.groupby(frame[col] // sample_interval, sort=True).first()
            trace_ids = resampled[fields["trace_id"]].drop_duplicates()
            selected = frame[frame[fields["trace_id"]].isin(trace_ids)]
            selected = selected.sort_values(
                [col, fields["trace_id"], fields["span_id"]], kind="mergesort"
            )
            extracted_data += (
                f"\n\n#### {fname}\n{E1_TIMESTAMP_NOTE}{header}"
                + selected.to_csv(index=False, lineterminator="\n")
            )

    if not extracted_data:
        extracted_data = "DATA NOT AVAILABLE\n"
    return extracted_data, selected_kpi


E0_FIELD_NOTE = (
    "\n\n### FIELD NOTES (E0)\n"
    "timestamp is Unix epoch seconds (UTC); local time is Asia/Shanghai (UTC+8), add 28800 s. "
    "Logs are timestamp,value. Metrics are grouped by resource and omit timestamps; numeric values are rounded to 2 decimals. "
    "Traces are grouped by trace ID and omit timestamps; spans list span_id,parent_id,duration,cmdb_id.\n"
)

ABLATION_PROFILES = (
    "e0", "e0_lc", "e0_lm", "e0_m", "e0_t", "e0_p", "e0_g", "e0_f", "e1_g", "e1",
)


def _log_profile_text(df_list, target_timestamp, *, include_cmdb=False,
                      include_name=False, include_id=False, safe_csv=False):
    out = ""
    for fname, df_file in df_list:
        frame, col = _window_frame(df_file, target_timestamp)
        columns = [col]
        for name, include in (("cmdb_id", include_cmdb), ("log_name", include_name),
                              ("log_id", include_id)):
            if include and name in frame.columns:
                columns.append(name)
        if "value" not in frame.columns:
            raise IndexError(f"Missing 'value' column in {fname}")
        columns.append("value")
        out += f'\n\n#### {fname} Schema: ' + ','.join(columns) + '\n'
        if frame.empty:
            out += "DATA NOT AVAILABLE\n"
        elif safe_csv:
            out += frame[columns].to_csv(index=False, lineterminator="\n")
        else:
            out += "\n".join(frame[columns].astype(str).agg(','.join, axis=1)) + "\n"
    return out or "DATA NOT AVAILABLE\n"


def _metric_profile_text(df_list, target_timestamp, *, include_timestamp=False,
                         raw_precision=False, all_fields=False, selected_kpi=None):
    selected_kpi = selected_kpi if selected_kpi is not None else set()
    out = ""
    for fname, df_file in df_list:
        frame, col = _window_frame(df_file, target_timestamp)
        kpi_field = next(
            (name for name in ["name", "kpi_name", "serviceName", "tc", "service"]
             if name in df_file.columns), None
        )
        if kpi_field is None:
            raise IndexError("There is no 'name' or 'serviceName' indicating the kpi_name of the data entries")
        for kpi in frame[kpi_field].drop_duplicates():
            selected_kpi.add(kpi)

        if "cmdb_id" in frame.columns:
            resource = frame["cmdb_id"].astype(str) + "_" + frame[kpi_field].astype(str)
        else:
            resource = frame[kpi_field].astype(str)
        work = frame.assign(resource_name=resource)

        if all_fields:
            out += f'\n\n#### {fname} Schema: ' + ','.join(frame.columns) + '\n'
            if work.empty:
                out += "DATA NOT AVAILABLE\n"
                continue
            for resource_name, group in work.groupby("resource_name", sort=True):
                group = group.copy().sort_values(col, kind="mergesort")
                out += f'{resource_name}\n```\n'
                out += group.drop(columns=["resource_name"]).to_csv(index=False, lineterminator="\n")
                out += '```\n'
            continue

        work = work.drop(columns=[name for name in ("cmdb_id", kpi_field, "itemid", "bomc_id")
                                  if name in work.columns])
        row_columns = [name for name in work.columns if name != "resource_name"]
        if not include_timestamp:
            row_columns = [name for name in row_columns if name != col]
        out += f'\n\n#### {fname} Schema: ' + ','.join(row_columns) + '\n'
        if work.empty:
            out += "DATA NOT AVAILABLE\n"
            continue
        for resource_name, group in work.groupby("resource_name", sort=True):
            group = group.copy()
            if not raw_precision:
                numeric = group.select_dtypes(include="number").columns
                group[numeric] = group[numeric].round(2)
            group = group.drop(columns=["resource_name"])
            if not include_timestamp:
                group = group.drop(columns=[col], errors="ignore")
            if group.empty:
                out += f'{resource_name}\n```\nDATA NOT AVAILABLE\n```\n'
            else:
                out += f'{resource_name}\n```\n' + "\n".join(
                    group.astype(str).agg(','.join, axis=1)
                ) + '\n```\n'
    return out or "DATA NOT AVAILABLE\n", selected_kpi


def _trace_profile_text(df_list, target_timestamp, sample_interval, *,
                        include_timestamp=False, include_trace_id=False,
                        raw_precision=False, all_fields=False):
    out = ""
    for fname, df_file in df_list:
        frame, col = _window_frame(df_file, target_timestamp)
        fields = {}
        for role, options in {
            "trace_id": ["traceId", "trace_id"],
            "span_id": ["id", "span_id"],
            "parent_id": ["pid", "parent_id", "parent_span"],
            "duration": ["elapsedTime", "duration"],
        }.items():
            fields[role] = next((name for name in options if name in df_file.columns), None)
            if fields[role] is None:
                raise IndexError(f"Missing trace field {role!r} in {fname}")
        required = [col, fields["trace_id"], fields["span_id"],
                    fields["parent_id"], fields["duration"], "cmdb_id"]
        missing = [name for name in required if name not in frame.columns]
        if missing:
            raise IndexError(f"Missing trace columns {missing} in {fname}")
        frame = frame[required]

        schema = [name for name in required
                  if (include_timestamp or name != col)
                  and (include_trace_id or name != fields["trace_id"])]
        out += f'\n\n#### {fname} Schema: ' + ','.join(schema) + '\n'
        if frame.empty:
            out += "DATA NOT AVAILABLE\n"
            continue
        resampled = frame.groupby(frame[col] // sample_interval, sort=True).first()
        trace_ids = resampled[fields["trace_id"]].drop_duplicates()
        selected = frame[frame[fields["trace_id"]].isin(trace_ids)]
        selected = selected.sort_values(col, kind="mergesort")
        row_columns = ([col] if include_timestamp else []) + (
            [fields["trace_id"]] if include_trace_id else []
        ) + [name for name in required if name not in (col, fields["trace_id"])]

        for trace_id, group in selected.groupby(fields["trace_id"], sort=False):
            group = group.copy()
            if not raw_precision:
                numeric = group.select_dtypes(include="number").columns
                group[numeric] = group[numeric].round(2)
            out += f'Trace ID: {trace_id}\n```\n'
            if all_fields:
                out += group[required].to_csv(index=False, lineterminator="\n")
            else:
                out += "\n".join(group[row_columns].astype(str).agg(','.join, axis=1)) + "\n"
            out += '```\n'
    return out or "DATA NOT AVAILABLE\n"


def extract_period_data_profile(df_list, data_type, target_timestamp,
                                sample_interval=60, selected_kpi=None,
                                profile="e0") -> tuple:
    """Dispatch one explicitly named serialization profile."""
    if profile not in ABLATION_PROFILES:
        raise ValueError(f"Unsupported serialization profile: {profile!r}")
    if profile == "e0":
        return extract_period_data(
            df_list, data_type, target_timestamp, sample_interval,
            selected_kpi=selected_kpi,
        )
    if profile in ("e1", "e1_g"):
        return extract_period_data_e1(
            df_list, data_type, target_timestamp, sample_interval,
            selected_kpi=selected_kpi,
        )
    if profile == "e0_g":
        return extract_period_data(
            df_list, data_type, target_timestamp, sample_interval,
            selected_kpi=selected_kpi,
        )

    if data_type == "log":
        if profile == "e0_lc":
            return _log_profile_text(df_list, target_timestamp, include_cmdb=True), set()
        if profile == "e0_lm":
            return _log_profile_text(
                df_list, target_timestamp, include_name=True, include_id=True
            ), set()
        if profile == "e0_f":
            return _log_profile_text(
                df_list, target_timestamp, include_cmdb=True,
                include_name=True, include_id=True, safe_csv=True,
            ), set()

    elif data_type == "metric":
        if profile == "e0_m":
            return _metric_profile_text(
                df_list, target_timestamp, include_timestamp=True,
                selected_kpi=selected_kpi,
            )
        if profile == "e0_p":
            return _metric_profile_text(
                df_list, target_timestamp, raw_precision=True,
                selected_kpi=selected_kpi,
            )
        if profile == "e0_f":
            return _metric_profile_text(
                df_list, target_timestamp, all_fields=True,
                selected_kpi=selected_kpi,
            )

    elif data_type == "trace":
        if profile == "e0_t":
            return _trace_profile_text(
                df_list, target_timestamp, sample_interval,
                include_timestamp=True, include_trace_id=True,
            ), set()
        if profile == "e0_p":
            return _trace_profile_text(
                df_list, target_timestamp, sample_interval,
                raw_precision=True,
            ), set()
        if profile == "e0_f":
            return _trace_profile_text(
                df_list, target_timestamp, sample_interval,
                include_timestamp=True, include_trace_id=True,
                raw_precision=True, all_fields=True,
            ), set()

    return extract_period_data(
        df_list, data_type, target_timestamp, sample_interval,
        selected_kpi=selected_kpi,
    )


def main(args, uid=None):
    import rca.baseline.rca_agent.prompt.agent_prompt as ap
    if args.dataset == "Telecom":
        import rca.baseline.rca_agent.prompt.basic_prompt_Telecom as bp
    elif args.dataset == "Bank":
        import rca.baseline.rca_agent.prompt.basic_prompt_Bank as bp
    elif args.dataset == "Market/cloudbed-1" or args.dataset == "Market/cloudbed-2":
        import rca.baseline.rca_agent.prompt.basic_prompt_Market as bp
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset!r}")

    if args.mode not in ("direct", "cot"):
        raise ValueError(f"Unsupported mode: {args.mode!r}")
    if args.sample_num < 1:
        raise ValueError("sample_num must be at least 1")
    if args.sample_interval <= 0:
        raise ValueError("sample_interval must be positive")
    if args.chunksize <= 0:
        raise ValueError("chunksize must be positive")
    serialization = getattr(args, "serialization", "e0")
    if serialization not in ABLATION_PROFILES:
        raise ValueError(f"Unsupported serialization profile: {serialization!r}")
    extract = extract_period_data_profile
    prompt_profile = "e1" if serialization == "e1" else "e0"
    field_notes = E0_FIELD_NOTE if serialization == "e0_g" else None

    uid = uid or datetime.now().strftime('%Y-%m-%d_%H-%M-%S')

    inst_file = f"dataset/{args.dataset}/query.csv"
    gt_file = f"dataset/{args.dataset}/record.csv"
    eval_file, obs_path, unique_obs_path = _run_paths(args, uid)

    if not os.path.exists(inst_file) or not os.path.exists(gt_file):
        raise FileNotFoundError("Please download the dataset first.")
    instruct_data = pd.read_csv(inst_file)
    gt_data = pd.read_csv(gt_file)
    
    if not os.path.exists(f"{unique_obs_path}/prompt"):
        os.makedirs(f"{unique_obs_path}/prompt")
    if not os.path.exists(eval_file):
        if not os.path.exists(f"test/result/{args.dataset}"):
            os.makedirs(f"test/result/{args.dataset}")
        eval_df = pd.DataFrame(columns=["instruction", "prediction", "groundtruth", "passed", "failed", "score"])
    else:
        eval_df = pd.read_csv(eval_file)

    logfile = f"{unique_obs_path}/batch.log"
    logger.remove()
    logger.add(sys.stdout, colorize=True, enqueue=True, level="INFO")
    logger.add(logfile, colorize=True, enqueue=True, level="INFO", encoding="utf-8")
    
    scores = {
        "total": 0,
        "easy": 0,
        "middle": 0,
        "hard": 0,
    }
    nums = {
        "total": 0,
        "easy": 0,
        "middle": 0,
        "hard": 0,
    }
    
    logger.info(f"Using dataset: {args.dataset}")
    logger.info(f"Using model: {configs['MODEL'].split('/')[-1]}")
    logger.info(f"Serialization profile: {serialization}")
    cand = bp.cand
    tokenizer = tiktoken.encoding_for_model("gpt-4o")
    
    for idx, row in instruct_data.iterrows():

        if idx < args.start_idx:
                continue
        if idx > args.end_idx:
            break

        try:
            instruction = row["instruction"]
            timestamp = int(gt_data.iloc[idx]["timestamp"])
            date_time = gt_data.iloc[idx]["datetime"].split(" ")[0].replace("-","_")
            task_index = row["task_index"]
            scoring_points = row["scoring_points"]
            task_id = int(task_index.split('_')[1])

            if task_id <= 3:
                catalog = "easy"
            elif task_id <= 6:
                catalog = "middle"
            elif task_id <= 7:
                catalog = "hard"
            else:
                logger.error(f"Unknown task id {task_id} for {task_index}; skipping row {idx}.")
                continue

            incident_data = load_incident_dataframes(
                args.dataset, timestamp, date_time, chunksize=args.chunksize
            )
        except Exception as e:
            logger.opt(exception=e).error(f"Could not prepare row {idx}: {e}")
            continue

        sample_scores = []
        for i in range(args.sample_num):
            uuid = uid + f"_#{idx}-{i}"
            promptfile = f"{unique_obs_path}/prompt/{uuid}.txt"
            logger.debug('\n' + "#"*80 + f"\n{uuid}: {task_index}\n" + "#"*80)

            try:
                period_data = dict()

                if args.dataset != "Telecom":
                    period_data["log"], _ = extract(incident_data["log"],
                                                            "log", timestamp,
                                                            sample_interval=args.sample_interval,
                                                            profile=serialization,
                                                            )

                period_data["trace"], _ = extract(incident_data["trace"],
                                                            "trace",
                                                            timestamp,
                                                            sample_interval=args.sample_interval,
                                                            profile=serialization,
                                                            )

                selected_kpi = set()
                logger.info("Sampling Started.")
                period_data['metric'], selected_kpi = extract(
                    incident_data["metric"],
                    "metric",
                    timestamp,
                    sample_interval=args.sample_interval,
                    selected_kpi=selected_kpi,
                    profile=serialization,
                )

                logger.info(f"Selected KPI number: {len(selected_kpi)}")
                logger.info(f"Sampling Finished. Total tokens: {_telemetry_token_count(period_data, tokenizer)}")

                if args.mode == "direct":
                    model = DirectLM(gt_data, cand)
                else:
                    model = CoTLM(gt_data, cand)

                sampling_description = (
                    "logs and metrics: full 30-minute window; "
                    f"traces: sampled every {args.sample_interval} s"
                )
                prediction, prompt = model.run(
                    instruction, period_data, args.sample_interval, logger,
                    sampling_description=sampling_description,
                    serialization_profile=prompt_profile,
                    field_notes=field_notes,
                )
                _write_prompt_file(promptfile, prompt, prediction)

                new_eval_df = pd.DataFrame([{"row_id": idx,
                                            "task_index": task_index,
                                            "instruction": instruction, 
                                            "prediction": prediction,
                                            "groundtruth": '\n'.join([f'{col}: {gt_data.iloc[idx][col]}' for col in gt_data.columns if col != 'description']),
                                            "passed": "N/A",
                                            "failed": "N/A", 
                                            "score": "N/A"}])
                eval_df = pd.concat([eval_df, new_eval_df], 
                                    ignore_index=True)
                eval_df.to_csv(eval_file, 
                                index=False)

                if prediction == "EXCEED!":
                    passed_criteria = ["EXCEED!"]
                    failed_criteria = ["EXCEED!"]
                    score = 0.0
                else:
                    passed_criteria, failed_criteria, score = evaluate(prediction, scoring_points)
                logger.info(f"Prediction: {prediction}")
                logger.info(f"Scoring Points: {scoring_points}")
                logger.info(f"Passed Criteria: {passed_criteria}")
                logger.info(f"Failed Criteria: {failed_criteria}")
                logger.info(f"Score: {score}")
                sample_scores.append(float(score))

                eval_df.loc[eval_df.index[-1], "passed"] = '\n'.join(passed_criteria)
                eval_df.loc[eval_df.index[-1], "failed"] = '\n'.join(failed_criteria)
                eval_df.loc[eval_df.index[-1], "score"] = score
                eval_df.to_csv(eval_file, 
                                index=False)
                
            except Exception as e:
                logger.opt(exception=e).error(f"Sample {i} for row {idx} failed: {e}")
                continue

        if not _accumulate_row_score(scores, nums, catalog, sample_scores):
            logger.warning(f"No successful samples for row {idx}; it is not counted in score totals.")

    return scores, nums

    
                        
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="Market/cloudbed-1")
    parser.add_argument("--sample_num", type=int, default=1)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--end_idx", type=int, default=150)
    parser.add_argument("--sample_interval", type=int, default=60)
    parser.add_argument("--chunksize", type=int, default=500_000)
    parser.add_argument("--serialization", type=str, choices=list(ABLATION_PROFILES), default="e0")
    parser.add_argument("--mode", type=str, choices=["direct", "cot"], default="direct")
    parser.add_argument("--tag", type=str, default='lm')
    
    args = parser.parse_args()

    main(args)

