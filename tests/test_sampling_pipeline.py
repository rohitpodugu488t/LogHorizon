"""Regression tests for the LogHorizon sampling/execution pipeline.

Synthetic DataFrames here are unit-test fixtures only; they are not presented
as experimental evidence.
"""

import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd

# api_router loads configuration at import time. Use a harmless temporary
# configuration so these tests never read the developer's real config/key.
_BOOTSTRAP_DIR = tempfile.TemporaryDirectory(prefix="loghorizon-r2-bootstrap-")
_BOOTSTRAP_CONFIG = Path(_BOOTSTRAP_DIR.name) / "config.json"
_BOOTSTRAP_CONFIG.write_text(
    json.dumps(
        {
            "subq": {
                "model": "bootstrap-model",
                "api_key": "bootstrap-test-key",
                "base_url": "http://127.0.0.1:9/v1",
            }
        }
    ),
    encoding="utf-8",
)
os.environ["API_CONFIG_PATH"] = str(_BOOTSTRAP_CONFIG)
os.environ.pop("SUBQ_API_KEY", None)

from rca import run_sampling_balanced as pipeline  # noqa: E402
from rca.baseline.cot_lm import CoTLM  # noqa: E402
from rca.baseline.direct_lm import DirectLM  # noqa: E402


class FakeTokenizer:
    def encode(self, text):
        return list(str(text))


class HelperTests(unittest.TestCase):
    def test_window_bounds_are_half_open_and_half_hour_aligned(self):
        self.assertEqual(pipeline._window_bounds(1614841020), (1614839400, 1614841200))
        self.assertEqual(pipeline._window_bounds(1614839400), (1614839400, 1614841200))
        self.assertEqual(pipeline._window_bounds(1614839399), (1614837600, 1614839400))

    def test_timestamp_normalization_units(self):
        self.assertEqual(pipeline._normalize_timestamp(1614841020), 1614841020)
        self.assertAlmostEqual(pipeline._normalize_timestamp(1614841020123), 1614841020.123)
        self.assertAlmostEqual(pipeline._normalize_timestamp(1614841020123456), 1614841020.123456)
        self.assertEqual(pipeline._normalize_timestamp(1614841020.0), 1614841020)

    def test_timestamp_normalization_rejects_garbage(self):
        with self.assertRaises(ValueError):
            pipeline._normalize_timestamp("not-a-timestamp")
        with self.assertRaises(ValueError):
            pipeline._normalize_timestamp(float("inf"))

    def test_run_paths_uses_explicit_uid(self):
        args = SimpleNamespace(dataset="Bank", tag="lm", mode="direct")
        eval_file, obs_path, unique = pipeline._run_paths(args, "fixed-uid")
        self.assertTrue(eval_file.endswith(".csv"))
        self.assertEqual(unique, f"{obs_path}/fixed-uid")
        self.assertNotIn("uid", vars(pipeline))

    def test_prompt_file_is_written_as_utf8(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompt.txt"
            pipeline._write_prompt_file(
                str(path), [{"content": "故障-é"}], "ok-✅"
            )
            raw = path.read_bytes()
            self.assertEqual(raw.decode("utf-8").replace("\r\n", "\n"), "故障-é\n\nok-✅")

    def test_accumulate_single_sample(self):
        scores = {"total": 0, "easy": 0, "middle": 0, "hard": 0}
        nums = {"total": 0, "easy": 0, "middle": 0, "hard": 0}
        self.assertTrue(pipeline._accumulate_row_score(scores, nums, "middle", [0.5]))
        self.assertEqual(scores["total"], 0.5)
        self.assertEqual(scores["middle"], 0.5)
        self.assertEqual(nums["total"], 1)
        self.assertEqual(nums["middle"], 1)

    def test_accumulate_multiple_samples_counts_best_once(self):
        scores = {"total": 0, "easy": 0, "middle": 0, "hard": 0}
        nums = {"total": 0, "easy": 0, "middle": 0, "hard": 0}
        pipeline._accumulate_row_score(scores, nums, "hard", [0.25, 1.0, 0.5])
        self.assertEqual(scores["total"], 1.0)
        self.assertEqual(scores["hard"], 1.0)
        self.assertEqual(nums["total"], 1)
        self.assertEqual(nums["hard"], 1)

    def test_accumulate_all_samples_failed_does_nothing(self):
        scores = {"total": 0, "easy": 0, "middle": 0, "hard": 0}
        nums = {"total": 0, "easy": 0, "middle": 0, "hard": 0}
        self.assertFalse(pipeline._accumulate_row_score(scores, nums, "easy", []))
        self.assertEqual(scores, {"total": 0, "easy": 0, "middle": 0, "hard": 0})
        self.assertEqual(nums, {"total": 0, "easy": 0, "middle": 0, "hard": 0})

    def test_accumulate_successful_zero_score_counts_row(self):
        scores = {"total": 0, "easy": 0, "middle": 0, "hard": 0}
        nums = {"total": 0, "easy": 0, "middle": 0, "hard": 0}
        self.assertTrue(pipeline._accumulate_row_score(scores, nums, "easy", [0.0]))
        self.assertEqual(scores["total"], 0.0)
        self.assertEqual(nums["total"], 1)


class ExtractPeriodDataTests(unittest.TestCase):
    TARGET = 1000  # window [0, 1800)

    @staticmethod
    def _log_df(rows):
        return pd.DataFrame(
            rows,
            columns=["index", "timestamp", "cmdb_id", "log_id", "log_name", "value"],
        )

    @staticmethod
    def _metric_df(rows):
        return pd.DataFrame(
            rows, columns=["index", "timestamp", "cmdb_id", "kpi_name", "value"]
        )

    @staticmethod
    def _trace_df(rows):
        return pd.DataFrame(
            rows,
            columns=["index", "timestamp", "traceId", "span_id", "pid", "duration", "cmdb_id"],
        )

    def test_log_window_boundaries_order_duplicates_and_unicode(self):
        df = self._log_df([
            (0, -1, "svc", "l0", "n", "outside-before"),
            (1, 900, "svc", "l1", "n", "middle"),
            (2, 100, "svc", "l2", "n", "故障-é"),
            (3, 100, "svc", "l2", "n", "故障-é"),
            (4, 0, "svc", "l3", "n", "at-start"),
            (5, 1799, "svc", "l4", "n", "before-end"),
            (6, 1800, "svc", "l5", "n", "at-end"),
        ])
        text, _ = pipeline.extract_period_data(
            [("log_service.csv", df)], "log", self.TARGET
        )
        self.assertIn("Schema: timestamp,value", text)
        self.assertIn("at-start", text)
        self.assertIn("before-end", text)
        self.assertIn("故障-é", text)
        self.assertEqual(text.count("故障-é"), 2)  # legitimate duplicates preserved
        self.assertNotIn("outside-before", text)
        self.assertNotIn("at-end", text)
        self.assertLess(text.index("at-start"), text.index("middle"))
        self.assertLess(text.index("middle"), text.index("before-end"))

    def test_log_empty_window_is_explicit(self):
        df = self._log_df([(0, 5000, "svc", "l", "n", "outside")])
        text, _ = pipeline.extract_period_data([("log_service.csv", df)], "log", self.TARGET)
        self.assertIn("DATA NOT AVAILABLE", text)

    def test_empty_file_list_is_explicit(self):
        text, _ = pipeline.extract_period_data([], "log", self.TARGET)
        self.assertEqual(text, "DATA NOT AVAILABLE\n")

    def test_metric_collects_all_kpis_and_rounds_values(self):
        df = self._metric_df([
            (0, 200, "dockerB", "mem", 3.14159),
            (1, 100, "dockerA", "cpu", 1.2345),
            (2, 100, "dockerA", "mem", 2.0),
            (3, 1800, "dockerA", "cpu", 9.9),
        ])
        selected = set()
        text, selected = pipeline.extract_period_data(
            [("metric_container.csv", df)], "metric", self.TARGET, selected_kpi=selected
        )
        self.assertEqual(selected, {"cpu", "mem"})
        self.assertIn("dockerA_cpu", text)
        self.assertIn("dockerA_mem", text)
        self.assertIn("dockerB_mem", text)
        self.assertIn("1.23", text)
        self.assertIn("3.14", text)
        self.assertNotIn("9.9", text)
        self.assertNotIn("timestamp", text.split("Schema:", 1)[1].splitlines()[0])

    def test_metric_empty_is_explicit(self):
        df = self._metric_df([(0, 5000, "dockerA", "cpu", 1.0)])
        selected = set()
        text, selected = pipeline.extract_period_data(
            [("metric_container.csv", df)], "metric", self.TARGET, selected_kpi=selected
        )
        self.assertIn("DATA NOT AVAILABLE", text)
        self.assertEqual(selected, set())

    def test_trace_sampling_keeps_complete_trace_relationships(self):
        df = self._trace_df([
            (0, 10, "A", "a1", "root", 5.0, "svcA"),
            (1, 20, "A", "a2", "a1", 7.0, "svcA"),
            (2, 400, "A", "a3", "a1", 9.0, "svcA"),
            (3, 70, "B", "b1", "root", 3.0, "svcB"),
            (4, 80, "B", "b2", "b1", 4.0, "svcB"),
            (5, 2000, "C", "c1", "root", 1.0, "svcC"),
        ])
        sampled, _ = pipeline.extract_period_data(
            [("trace_span.csv", df)], "trace", self.TARGET, sample_interval=300
        )
        self.assertIn("Trace ID: A", sampled)
        self.assertNotIn("Trace ID: B", sampled)
        for span in ("a1", "a2", "a3"):
            self.assertEqual(len(re.findall(rf"^{span},", sampled, re.MULTILINE)), 1)

        denser, _ = pipeline.extract_period_data(
            [("trace_span.csv", df)], "trace", self.TARGET, sample_interval=60
        )
        self.assertIn("Trace ID: A", denser)
        self.assertIn("Trace ID: B", denser)
        self.assertNotIn("Trace ID: C", denser)
        self.assertLess(denser.index("Trace ID: A"), denser.index("Trace ID: B"))
        for span in ("a1", "a2", "a3", "b1", "b2"):
            self.assertEqual(len(re.findall(rf"^{span},", denser, re.MULTILINE)), 1)

    def test_trace_empty_is_explicit(self):
        df = self._trace_df([(0, 5000, "A", "a1", "root", 1.0, "svcA")])
        text, _ = pipeline.extract_period_data(
            [("trace_span.csv", df)], "trace", self.TARGET, sample_interval=60
        )
        self.assertIn("DATA NOT AVAILABLE", text)

    def test_sample_interval_only_changes_traces(self):
        log_df = self._log_df([(0, 100, "svc", "l", "n", "entry")])
        metric_df = self._metric_df([(0, 100, "dockerA", "cpu", 1.234)])
        trace_df = self._trace_df([
            (0, 10, "A", "a1", "root", 5.0, "svcA"),
            (1, 50, "B", "b1", "root", 3.0, "svcB"),
        ])

        log_5, _ = pipeline.extract_period_data([("log.csv", log_df)], "log", self.TARGET, sample_interval=5)
        log_60, _ = pipeline.extract_period_data([("log.csv", log_df)], "log", self.TARGET, sample_interval=60)
        metric_5, _ = pipeline.extract_period_data([("metric.csv", metric_df)], "metric", self.TARGET, sample_interval=5)
        metric_60, _ = pipeline.extract_period_data([("metric.csv", metric_df)], "metric", self.TARGET, sample_interval=60)
        trace_5, _ = pipeline.extract_period_data([("trace.csv", trace_df)], "trace", self.TARGET, sample_interval=5)
        trace_60, _ = pipeline.extract_period_data([("trace.csv", trace_df)], "trace", self.TARGET, sample_interval=60)

        self.assertEqual(log_5, log_60)
        self.assertEqual(metric_5, metric_60)
        self.assertNotEqual(trace_5, trace_60)

    def test_invalid_data_type_and_interval_are_rejected(self):
        with self.assertRaises(ValueError):
            pipeline.extract_period_data([], "unknown", self.TARGET)
        with self.assertRaises(ValueError):
            pipeline.extract_period_data([], "log", self.TARGET, sample_interval=0)


class CacheDataFrameTests(unittest.TestCase):
    def test_files_are_sorted_and_timestamps_normalized(self):
        tmp = tempfile.TemporaryDirectory(prefix="loghorizon-r2-cache-")
        self.addCleanup(tmp.cleanup)
        old_cwd = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, old_cwd)
        log_dir = Path("dataset/Bank/telemetry/2021_03_04/log")
        log_dir.mkdir(parents=True)
        (log_dir / "b.csv").write_text(
            "timestamp,cmdb_id,log_id,log_name,value\n1614841020123,svc,l,n,ms\n",
            encoding="utf-8",
        )
        (log_dir / "a.csv").write_text(
            "timestamp,cmdb_id,log_id,log_name,value\n1614841020,svc,l,n,seconds\n",
            encoding="utf-8",
        )
        df_dict, _, _ = pipeline.cache_df_dict("Bank")
        entries = df_dict["2021_03_04"]["log"]
        self.assertEqual([name for name, _ in entries], ["a.csv", "b.csv"])
        self.assertEqual(entries[0][1]["timestamp"].iloc[0], 1614841020)
        self.assertAlmostEqual(entries[1][1]["timestamp"].iloc[0], 1614841020.123)


class PromptHeaderTests(unittest.TestCase):
    def _run(self, model_class, module, sampling_description=None):
        with mock.patch.object(module.tiktoken, "encoding_for_model", return_value=FakeTokenizer()):
            with mock.patch.object(module, "get_chat_completion", return_value="answer"):
                model = model_class(None, "candidate-schema")
                return model.run(
                    "issue", {"log": "", "metric": "M", "trace": "T"}, 30, mock.MagicMock(),
                    sampling_description=sampling_description,
                )

    def test_direct_lm_balanced_header_and_empty_category(self):
        _, prompt = self._run(
            DirectLM, __import__("rca.baseline.direct_lm", fromlist=["x"]),
            sampling_description="logs and metrics: full 30-minute window; traces: sampled every 30 s",
        )
        content = prompt[0]["content"]
        self.assertIn("## TELEMETRY DATA (logs and metrics: full 30-minute window; traces: sampled every 30 s):", content)
        self.assertIn("### LOG DATA\nDATA NOT AVAILABLE", content)

    def test_direct_lm_default_header_preserved_for_oracle_callers(self):
        _, prompt = self._run(DirectLM, __import__("rca.baseline.direct_lm", fromlist=["x"]))
        self.assertIn("## TELEMETRY DATA (Sampled every 0.5 min):", prompt[0]["content"])

    def test_cot_lm_header(self):
        _, prompt = self._run(
            CoTLM, __import__("rca.baseline.cot_lm", fromlist=["x"]),
            sampling_description="custom description",
        )
        self.assertIn("## TELEMETRY DATA (custom description):", prompt[0]["content"])


class MainAggregationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="loghorizon-r2-main-")
        self.addCleanup(self._tmp.cleanup)
        self._old_cwd = os.getcwd()
        os.chdir(self._tmp.name)
        self.addCleanup(os.chdir, self._old_cwd)
        Path("dataset/Bank").mkdir(parents=True)
        Path("dataset/Bank/query.csv").write_text("placeholder", encoding="utf-8")
        Path("dataset/Bank/record.csv").write_text("placeholder", encoding="utf-8")

    def _run_main(self, predictions):
        args = SimpleNamespace(
            dataset="Bank", sample_num=len(predictions), start_idx=0, end_idx=0,
            sample_interval=60, chunksize=1000, mode="direct", tag="lm",
        )
        query_df = pd.DataFrame([{
            "task_index": "task_6", "instruction": "issue", "scoring_points": "points",
        }])
        record_df = pd.DataFrame([{
            "timestamp": 1614841020.0, "datetime": "2021-03-04 14:57:00",
            "component": "C", "reason": "R",
        }])
        score_map = {"p0": 0.0, "p1": 0.5, "p2": 1.0}
        remaining = list(predictions)

        class FakeModel:
            def __init__(self, oracle, schema):
                pass

            def run(self, instruction, period_data, sample_interval, logger,
                    sampling_description=None, serialization_profile=None,
                    field_notes=None):
                item = remaining.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item, [{"content": f"prompt-{item}"}]

        def fake_read_csv(path, *a, **kw):
            path = str(path)
            if path.endswith("query.csv"):
                return query_df.copy()
            if path.endswith("record.csv"):
                return record_df.copy()
            raise AssertionError(f"Unexpected read_csv: {path}")

        def fake_evaluate(prediction, scoring_points):
            return [], [], score_map[prediction]

        with mock.patch.object(pipeline.pd, "read_csv", side_effect=fake_read_csv), \
             mock.patch.object(pipeline, "load_incident_dataframes", return_value=(
                 {"log": [], "metric": [], "trace": []})), \
             mock.patch.object(pipeline, "extract_period_data", return_value=("DATA", set())), \
             mock.patch.object(pipeline, "DirectLM", FakeModel), \
             mock.patch.object(pipeline, "evaluate", side_effect=fake_evaluate), \
             mock.patch.object(pipeline.tiktoken, "encoding_for_model", return_value=FakeTokenizer()), \
             mock.patch.object(pipeline, "logger", mock.MagicMock()):
            return pipeline.main(args, uid="fixed-uid")

    def test_single_sample_aggregation(self):
        scores, nums = self._run_main(["p1"])
        self.assertEqual(scores, {"total": 0.5, "easy": 0, "middle": 0.5, "hard": 0})
        self.assertEqual(nums, {"total": 1, "easy": 0, "middle": 1, "hard": 0})
        self.assertTrue(list(Path("test/monitor").rglob("fixed-uid_#0-0.txt")))

    def test_multiple_samples_count_best_once(self):
        scores, nums = self._run_main(["p1", "p2"])
        self.assertEqual(scores["total"], 1.0)
        self.assertEqual(scores["middle"], 1.0)
        self.assertEqual(nums["total"], 1)
        self.assertEqual(nums["middle"], 1)

    def test_all_samples_failed_terminates_safely(self):
        scores, nums = self._run_main([RuntimeError("boom")])
        self.assertEqual(scores, {"total": 0, "easy": 0, "middle": 0, "hard": 0})
        self.assertEqual(nums, {"total": 0, "easy": 0, "middle": 0, "hard": 0})

    def test_mixed_failure_uses_successful_sample(self):
        scores, nums = self._run_main([RuntimeError("boom"), "p2"])
        self.assertEqual(scores["total"], 1.0)
        self.assertEqual(nums["total"], 1)

    def test_successful_zero_score_counts_row(self):
        scores, nums = self._run_main(["p0"])
        self.assertEqual(scores["total"], 0.0)
        self.assertEqual(nums["total"], 1)


if __name__ == "__main__":
    unittest.main()
