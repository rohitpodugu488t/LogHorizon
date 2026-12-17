"""R5B.5B tests for the serialization ablation profiles.

Synthetic fixtures only.
"""

import io
import json
import os
import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd

_BOOTSTRAP_DIR = tempfile.TemporaryDirectory(prefix="loghorizon-r5b5b-bootstrap-")
_BOOTSTRAP_CONFIG = Path(_BOOTSTRAP_DIR.name) / "config.json"
_BOOTSTRAP_CONFIG.write_text(
    json.dumps({
        "subq": {
            "model": "subq-savant-1.4",
            "api_key": "bootstrap-test-key",
            "base_url": "https://api.subq.ai/v1",
        }
    }),
    encoding="utf-8",
)
os.environ["API_CONFIG_PATH"] = str(_BOOTSTRAP_CONFIG)
os.environ.pop("SUBQ_API_KEY", None)

from rca import run_sampling_balanced as pipeline  # noqa: E402
from rca.baseline import direct_lm  # noqa: E402

TARGET = 1614841020
INTERVAL = 5

LOG = pd.DataFrame([
    (0, TARGET - 10, "Tomcat01", "l1", "gc", "hello, world"),
    (1, TARGET - 10, "Tomcat01", "l1", "gc", "hello, world"),
    (2, TARGET - 5, "IG02", "l2", "http", "line1\nline2"),
    (3, TARGET, "Mysql02", "l3", "slow", 'quote "x"'),
    (4, TARGET + 1, "Mysql02", "l4", "slow", "故障-é"),
    (5, TARGET + 180, "Mysql02", "l5", "slow", "at-end"),
], columns=["index", "timestamp", "cmdb_id", "log_id", "log_name", "value"])

METRIC = pd.DataFrame([
    (0, TARGET - 10, "dockerA", "cpu", 1.23456, "i1", "b1"),
    (1, TARGET, "dockerA", "mem", 2.0, "i2", "b1"),
    (2, TARGET + 1, "dockerB", "cpu", 3.14159, "i3", "b2"),
    (3, TARGET + 180, "dockerB", "cpu", 9.9, "i4", "b2"),
], columns=["index", "timestamp", "cmdb_id", "kpi_name", "value", "itemid", "bomc_id"])

APP = pd.DataFrame([
    (0, TARGET - 10, 99.0, 98.0, 10, 12.345, "ServiceTest1"),
    (1, TARGET, 99.0, 97.0, 11, 15.0, "ServiceTest2"),
], columns=["index", "timestamp", "rr", "sr", "cnt", "mrt", "tc"])

TRACE = pd.DataFrame([
    (0, TARGET - 1000, "svcA", "root", "a1", "A", 5.555),
    (1, TARGET - 900, "svcA", "a1", "a2", "A", 7.777),
    (2, TARGET - 20, "svcA", "a1", "a3", "A", 9.999),
    (3, TARGET - 900, "svcB", "root", "b1", "B", 3.333),
    (4, TARGET + 180, "svcC", "root", "c1", "C", 1.111),
], columns=["index", "timestamp", "cmdb_id", "parent_id", "span_id", "trace_id", "duration"])


def run_profile(profile, data_type, df, selected=None):
    return pipeline.extract_period_data_profile(
        [(f"{data_type}.csv", df)], data_type, TARGET,
        sample_interval=INTERVAL, selected_kpi=selected, profile=profile,
    )


def sections(text):
    result = {}
    for chunk in re.split(r"\n\n#### ", text)[1:]:
        name, body = chunk.split("\n", 1)
        result[name] = body
    return result


def raw_section(text, filename):
    """Return the body after the first line of a named file section."""
    for chunk in re.split(r"\n\n#### ", text)[1:]:
        first, body = chunk.split("\n", 1)
        if first.split(" Schema:")[0] == filename:
            return body
    raise KeyError(filename)


def fenced_csv(body):
    frames = []
    for block in re.findall(r"```\n(.*?)\n```", body, re.DOTALL):
        frames.append(pd.read_csv(io.StringIO(block)))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def row_counter(frame, columns):
    normalized = frame.copy()
    for column in columns:
        normalized[column] = normalized[column].astype(str)
    return Counter(normalized[columns].itertuples(index=False, name=None))


class ProfileCompatibilityTests(unittest.TestCase):
    def test_e0_and_e1_dispatch_to_frozen_functions(self):
        for data_type, df in (("log", LOG), ("metric", METRIC), ("trace", TRACE)):
            selected = set()
            self.assertEqual(
                run_profile("e0", data_type, df, selected),
                pipeline.extract_period_data(
                    [(f"{data_type}.csv", df)], data_type, TARGET, sample_interval=INTERVAL,
                ),
            )
        self.assertEqual(
            run_profile("e1", "log", LOG),
            pipeline.extract_period_data_e1(
                [("log.csv", LOG)], "log", TARGET, sample_interval=INTERVAL,
            ),
        )

    def test_e1_g_has_e1_telemetry(self):
        self.assertEqual(
            run_profile("e1_g", "trace", TRACE),
            run_profile("e1", "trace", TRACE),
        )

    def test_all_profiles_are_deterministic(self):
        for profile in pipeline.ABLATION_PROFILES:
            for data_type, df in (("log", LOG), ("metric", METRIC), ("trace", TRACE)):
                first = run_profile(profile, data_type, df, set())
                second = run_profile(profile, data_type, df, set())
                self.assertEqual(first, second, f"{profile}/{data_type}")


class SingleFactorProfileTests(unittest.TestCase):
    def test_e0_lc_restores_only_cmdb_id(self):
        text, _ = run_profile("e0_lc", "log", LOG)
        header = next(line for line in text.splitlines() if line.startswith("####"))
        self.assertIn("cmdb_id", header)
        self.assertNotIn("log_name", header)
        self.assertNotIn("log_id", header)
        self.assertIn("Tomcat01", text)

    def test_e0_lm_restores_name_and_id_only(self):
        text, _ = run_profile("e0_lm", "log", LOG)
        header = next(line for line in text.splitlines() if line.startswith("####"))
        self.assertIn("log_name", header)
        self.assertIn("log_id", header)
        self.assertNotIn("cmdb_id", header)

    def test_e0_m_adds_metric_timestamp_and_keeps_grouping_and_rounding(self):
        text, _ = run_profile("e0_m", "metric", METRIC)
        self.assertIn("Schema: timestamp,value", text)
        self.assertIn("dockerA_cpu\n```\n1614841010,1.23\n```", text)

    def test_e0_t_adds_trace_timestamp_and_trace_id_and_keeps_grouping(self):
        text, _ = run_profile("e0_t", "trace", TRACE)
        self.assertIn("Trace ID: A", text)
        self.assertIn("timestamp,trace_id,span_id,parent_id,duration,cmdb_id", text)
        self.assertIn("1614840020,A,a1,root,5.56,svcA", text)

    def test_e0_p_keeps_raw_precision_without_new_columns(self):
        metric, _ = run_profile("e0_p", "metric", METRIC)
        trace, _ = run_profile("e0_p", "trace", TRACE)
        self.assertIn("1.23456", metric)
        self.assertIn("5.555", trace)
        self.assertNotIn("timestamp,value", metric)
        self.assertNotIn("timestamp,trace_id", trace)

    def test_e0_g_prompt_note_only(self):
        class FakeTokenizer:
            def encode(self, text):
                return list(str(text))

        with mock.patch.object(direct_lm.tiktoken, "encoding_for_model", return_value=FakeTokenizer()):
            with mock.patch.object(direct_lm, "get_chat_completion", return_value="answer"):
                model = direct_lm.DirectLM(None, "schema")
                _, original = model.run("issue", {"log": "L"}, 30, mock.MagicMock())
                _, noted = model.run(
                    "issue", {"log": "L"}, 30, mock.MagicMock(),
                    field_notes=pipeline.E0_FIELD_NOTE,
                )
        self.assertNotIn("FIELD NOTES (E0)", original[0]["content"])
        self.assertIn("FIELD NOTES (E0)", noted[0]["content"])
        self.assertNotIn("SERIALIZATION NOTES (E1)", noted[0]["content"])


class FieldParityTests(unittest.TestCase):
    def test_e0_f_and_e1_g_have_equivalent_log_fields(self):
        e0f = raw_section(run_profile("e0_f", "log", LOG)[0], "log.csv")
        e1g = raw_section(run_profile("e1_g", "log", LOG)[0], "log.csv")
        e0f_rows = pd.read_csv(io.StringIO(e0f))
        e1g_rows = pd.read_csv(io.StringIO(e1g), comment="#")
        columns = ["timestamp", "cmdb_id", "log_name", "log_id", "value"]
        self.assertEqual(row_counter(e0f_rows, columns), row_counter(e1g_rows, columns))

    def test_e0_f_and_e1_g_have_equivalent_metric_fields(self):
        e0f = raw_section(run_profile("e0_f", "metric", METRIC)[0], "metric.csv")
        e1g = raw_section(run_profile("e1_g", "metric", METRIC)[0], "metric.csv")
        e0f_rows = fenced_csv(e0f)
        e1g_rows = pd.read_csv(io.StringIO(e1g), comment="#")
        columns = ["timestamp", "cmdb_id", "kpi_name", "value", "itemid", "bomc_id"]
        self.assertEqual(row_counter(e0f_rows, columns), row_counter(e1g_rows, columns))

    def test_e0_f_and_e1_g_have_equivalent_app_metric_fields(self):
        e0f = raw_section(run_profile("e0_f", "metric", APP)[0], "metric.csv")
        e1g = raw_section(run_profile("e1_g", "metric", APP)[0], "metric.csv")
        e0f_rows = fenced_csv(e0f)
        e1g_rows = pd.read_csv(io.StringIO(e1g), comment="#")
        columns = ["timestamp", "tc", "rr", "sr", "cnt", "mrt"]
        self.assertEqual(row_counter(e0f_rows, columns), row_counter(e1g_rows, columns))

    def test_e0_f_and_e1_g_have_equivalent_trace_fields(self):
        e0f = raw_section(run_profile("e0_f", "trace", TRACE)[0], "trace.csv")
        e1g = raw_section(run_profile("e1_g", "trace", TRACE)[0], "trace.csv")
        e0f_rows = fenced_csv(e0f)
        e1g_rows = pd.read_csv(io.StringIO(e1g), comment="#")
        columns = ["timestamp", "trace_id", "span_id", "parent_id", "duration", "cmdb_id"]
        self.assertEqual(row_counter(e0f_rows, columns), row_counter(e1g_rows, columns))
        self.assertEqual(set(e0f_rows["span_id"]), {"a1", "a2", "a3"})


class IsolationAndEmptyTests(unittest.TestCase):
    def test_empty_categories_for_every_profile(self):
        for profile in pipeline.ABLATION_PROFILES:
            for data_type in ("log", "metric", "trace"):
                text, _ = pipeline.extract_period_data_profile(
                    [], data_type, TARGET, profile=profile,
                )
                self.assertEqual(text, "DATA NOT AVAILABLE\n", f"{profile}/{data_type}")

    def test_every_profile_has_isolated_paths(self):
        seen = set()
        for profile in pipeline.ABLATION_PROFILES:
            args = SimpleNamespace(dataset="Bank", tag="t", mode="direct", serialization=profile)
            eval_file, obs_path, _ = pipeline._run_paths(args, "u")
            self.assertNotIn(eval_file, seen)
            self.assertNotIn(obs_path, seen)
            seen.update({eval_file, obs_path})
        e0 = pipeline._run_paths(SimpleNamespace(dataset="Bank", tag="t", mode="direct", serialization="e0"), "u")[0]
        e1 = pipeline._run_paths(SimpleNamespace(dataset="Bank", tag="t", mode="direct", serialization="e1"), "u")[0]
        self.assertNotIn("_e0", e0)
        self.assertIn("_e1", e1)

    def test_invalid_profile_is_rejected(self):
        with self.assertRaises(ValueError):
            pipeline.extract_period_data_profile([], "log", TARGET, profile="nope")


if __name__ == "__main__":
    unittest.main()
