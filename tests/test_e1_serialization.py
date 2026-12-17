"""R5B.1 tests for the E1 information-preserving serialization profile.

Synthetic fixtures only; these are unit-test inputs, not experimental evidence.
"""

import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd

_BOOTSTRAP_DIR = tempfile.TemporaryDirectory(prefix="loghorizon-r5b1-bootstrap-")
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
from rca.baseline import cot_lm, direct_lm  # noqa: E402

TARGET = 1614841020  # window [1614839400, 1614841200)


def log_df(rows):
    return pd.DataFrame(
        rows, columns=["index", "timestamp", "cmdb_id", "log_id", "log_name", "value"]
    )


def container_df(rows):
    return pd.DataFrame(
        rows, columns=["index", "timestamp", "cmdb_id", "kpi_name", "value"]
    )


def app_df(rows):
    return pd.DataFrame(
        rows, columns=["index", "timestamp", "rr", "sr", "cnt", "mrt", "tc"]
    )


def trace_df(rows):
    return pd.DataFrame(
        rows,
        columns=["index", "timestamp", "cmdb_id", "parent_id", "span_id", "trace_id", "duration"],
    )


def parse_section(text):
    """Parse one E1 file section (comment lines start with '#')."""
    body = text.split("\n", 1)[1]
    return pd.read_csv(io.StringIO(body), comment="#")


class E1SerializationTests(unittest.TestCase):
    def test_log_preserves_timestamp_component_name_and_content(self):
        df = log_df([
            (0, 1614839399, "svc", "l0", "n", "before"),
            (1, TARGET - 120, "svc", "l1", "n", "at-start"),
            (2, TARGET - 120, "Tomcat01", "l2", "gc", "故障-é"),
            (3, TARGET - 120, "Tomcat01", "l2", "gc", "故障-é"),
            (4, TARGET + 179, "svc", "l4", "n", "before-end"),
            (5, TARGET + 180, "svc", "l5", "n", "at-end"),
            (6, TARGET + 123, "svc", "l6", "n", "ms"),
        ])
        text, _ = pipeline.extract_period_data_e1(
            [("log_service.csv", df)], "log", TARGET
        )
        parsed = parse_section(text)
        self.assertEqual(list(parsed.columns), ["timestamp", "cmdb_id", "log_name", "log_id", "value"])
        self.assertEqual(len(parsed), 5)
        self.assertNotIn("before", parsed["value"].tolist())
        self.assertNotIn("at-end", parsed["value"].tolist())
        self.assertEqual(parsed["value"].tolist().count("故障-é"), 2)
        self.assertEqual(set(parsed["cmdb_id"]), {"svc", "Tomcat01"})
        self.assertEqual(parsed["timestamp"].tolist(), sorted(parsed["timestamp"].tolist()))

    def test_metric_preserves_timestamp_resource_and_kpi(self):
        container = container_df([
            (0, TARGET - 120, "dockerA", "cpu", 1.2345),
            (1, TARGET, "dockerA", "mem", 2.0),
            (2, TARGET + 180, "dockerA", "cpu", 9.9),
        ])
        selected = set()
        text, selected = pipeline.extract_period_data_e1(
            [("metric_container.csv", container)], "metric", TARGET,
            selected_kpi=selected,
        )
        parsed = parse_section(text)
        self.assertEqual(list(parsed.columns), ["timestamp", "cmdb_id", "kpi_name", "value"])
        self.assertEqual(len(parsed), 2)
        self.assertEqual(selected, {"cpu", "mem"})
        self.assertTrue(any(line.startswith("# columns: timestamp") for line in text.splitlines()))
        self.assertEqual(parsed["value"].tolist(), [1.2345, 2.0])

        app = app_df([(0, TARGET, 99.0, 98.0, 10, 12.5, "ServiceTest1")])
        app_text, _ = pipeline.extract_period_data_e1(
            [("metric_app.csv", app)], "metric", TARGET
        )
        app_parsed = parse_section(app_text)
        self.assertEqual(list(app_parsed.columns), ["timestamp", "tc", "rr", "sr", "cnt", "mrt"])
        self.assertEqual(app_parsed.iloc[0]["tc"], "ServiceTest1")

    def test_trace_preserves_fields_and_complete_selected_traces(self):
        df = trace_df([
            (0, TARGET - 1020, "svcA", "root", "a1", "A", 5.0),
            (1, TARGET - 920, "svcA", "a1", "a2", "A", 7.0),
            (2, TARGET - 20, "svcA", "a1", "a3", "A", 9.0),
            (3, TARGET - 920, "svcB", "root", "b1", "B", 3.0),
            (4, TARGET + 180, "svcC", "root", "c1", "C", 1.0),
        ])
        text, _ = pipeline.extract_period_data_e1(
            [("trace_span.csv", df)], "trace", TARGET, sample_interval=600
        )
        parsed = parse_section(text)
        self.assertEqual(
            list(parsed.columns),
            ["timestamp", "trace_id", "span_id", "parent_id", "duration", "cmdb_id"],
        )
        self.assertEqual(set(parsed["trace_id"]), {"A"})
        self.assertEqual(set(parsed["span_id"]), {"a1", "a2", "a3"})
        self.assertEqual(parsed["timestamp"].tolist(), sorted(parsed["timestamp"].tolist()))
        self.assertEqual(parsed[parsed["span_id"] == "a2"].iloc[0]["parent_id"], "a1")

    def test_empty_categories_are_explicit(self):
        for data_type in ("log", "metric", "trace"):
            text, _ = pipeline.extract_period_data_e1([], data_type, TARGET)
            self.assertEqual(text, "DATA NOT AVAILABLE\n")
        empty_log = log_df([])
        text, _ = pipeline.extract_period_data_e1(
            [("log_service.csv", empty_log)], "log", TARGET
        )
        self.assertIn("DATA NOT AVAILABLE", text)

    def test_duplicate_rows_are_preserved(self):
        row = (0, TARGET, "svc", "l", "n", "same")
        text, _ = pipeline.extract_period_data_e1(
            [("log_service.csv", log_df([row, (1, TARGET, "svc", "l", "n", "same")]))],
            "log", TARGET,
        )
        self.assertEqual(parse_section(text)["value"].tolist(), ["same", "same"])

    def test_deterministic_serialization(self):
        df = log_df([(i, TARGET + i, "svc", f"l{i}", "n", f"v{i}") for i in range(5)])
        first, _ = pipeline.extract_period_data_e1([("log_service.csv", df)], "log", TARGET)
        second, _ = pipeline.extract_period_data_e1([("log_service.csv", df)], "log", TARGET)
        self.assertEqual(first, second)

    def test_utf8_prompt_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompt.txt"
            pipeline._write_prompt_file(str(path), [{"content": "故障-é"}], "ok-✅")
            self.assertEqual(
                path.read_bytes().decode("utf-8").replace("\r\n", "\n"),
                "故障-é\n\nok-✅",
            )


class E0CompatibilityTests(unittest.TestCase):
    def test_e0_log_serialization_is_frozen(self):
        df = log_df([(0, TARGET, "svc", "l", "n", "v")])
        text, _ = pipeline.extract_period_data([("log_service.csv", df)], "log", TARGET)
        self.assertEqual(
            text, "\n\n#### log_service.csv Schema: timestamp,value\n1614841020,v\n"
        )

    def test_e0_metric_serialization_is_frozen(self):
        df = container_df([(0, TARGET, "dockerA", "cpu", 1.234)])
        text, _ = pipeline.extract_period_data(
            [("metric_container.csv", df)], "metric", TARGET, selected_kpi=set()
        )
        self.assertEqual(
            text,
            "\n\n#### metric_container.csv Schema: value\n"
            "dockerA_cpu\n```\n1.23\n```\n",
        )

    def test_e0_trace_serialization_is_frozen(self):
        df = trace_df([
            (0, TARGET, "svcA", "root", "a1", "A", 5.0),
            (1, TARGET + 1, "svcA", "a1", "a2", "A", 7.0),
        ])
        text, _ = pipeline.extract_period_data(
            [("trace_span.csv", df)], "trace", TARGET, sample_interval=60
        )
        self.assertEqual(
            text,
            "\n\n#### trace_span.csv Schema: span_id,parent_id,duration,cmdb_id\n"
            "Trace ID: A\n```\na1,root,5.0,svcA\na2,a1,7.0,svcA\n```\n",
        )

    def test_e1_profile_adds_guide_but_e0_does_not(self):
        class FakeTokenizer:
            def encode(self, text):
                return list(str(text))

        for module, model_class in ((direct_lm, direct_lm.DirectLM), (cot_lm, cot_lm.CoTLM)):
            with mock.patch.object(module.tiktoken, "encoding_for_model", return_value=FakeTokenizer()):
                with mock.patch.object(module, "get_chat_completion", return_value="answer"):
                    model = model_class(None, "schema")
                    _, e0_prompt = model.run("issue", {"log": "L"}, 30, mock.MagicMock())
                    _, e1_prompt = model.run(
                        "issue", {"log": "L"}, 30, mock.MagicMock(),
                        serialization_profile="e1",
                    )
            self.assertNotIn("SERIALIZATION NOTES (E1)", e0_prompt[0]["content"])
            self.assertIn("SERIALIZATION NOTES (E1)", e1_prompt[0]["content"])

    def test_run_paths_keeps_e0_and_separates_e1(self):
        base = SimpleNamespace(dataset="Bank", tag="lm", mode="direct")
        e0_eval, e0_obs, _ = pipeline._run_paths(SimpleNamespace(**vars(base), serialization="e0"), "u")
        e1_eval, e1_obs, _ = pipeline._run_paths(SimpleNamespace(**vars(base), serialization="e1"), "u")
        self.assertNotIn("_e1", e0_eval)
        self.assertIn("_e1", e1_eval)
        self.assertIn("_e1", e1_obs)


if __name__ == "__main__":
    unittest.main()
