"""R3 tests for incident-scoped, chunked telemetry loading.

Synthetic CSV fixtures are unit-test inputs only; they are not experimental
evidence. Real Bank validation is reported separately.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

# api_router loads configuration at import time; use a harmless temporary config.
_BOOTSTRAP_DIR = tempfile.TemporaryDirectory(prefix="loghorizon-r3-bootstrap-")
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


class TempCwdTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="loghorizon-r3-test-")
        self.addCleanup(self._tmp.cleanup)
        self._old_cwd = os.getcwd()
        os.chdir(self._tmp.name)
        self.addCleanup(os.chdir, self._old_cwd)
        self.root = Path(self._tmp.name)

    def write(self, relative_path, text):
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path


class ReadWindowFileTests(TempCwdTestCase):
    HEADER = "timestamp,cmdb_id,log_id,log_name,value\n"

    def test_chunk_boundaries_keep_every_window_row(self):
        rows = "".join(
            f"{ts},svc,l,n,value-{ts}\n" for ts in (0, 100, 200, 300, 400, 500)
        )
        path = self.write("data.csv", self.HEADER + rows)
        frame = pipeline._read_window_file(str(path), 100, 500, chunksize=2)
        self.assertEqual(frame["timestamp"].tolist(), [100, 200, 300, 400])
        self.assertEqual(len(frame), 4)

    def test_window_boundaries_are_half_open(self):
        rows = "99,a\n100,b\n1799,c\n1800,d\n"
        path = self.write("data.csv", "timestamp,value\n" + rows)
        frame = pipeline._read_window_file(str(path), 100, 1800, chunksize=1)
        self.assertEqual(frame["value"].tolist(), ["b", "c"])

    def test_mixed_timestamp_units_are_normalized(self):
        rows = (
            "1614841020,seconds\n"
            "1614841020123,milliseconds\n"
            "1614841020123456,microseconds\n"
        )
        path = self.write("data.csv", "timestamp,value\n" + rows)
        frame = pipeline._read_window_file(str(path), 1614841020, 1614841021, chunksize=1)
        self.assertEqual(len(frame), 3)
        self.assertAlmostEqual(frame["timestamp"].tolist()[0], 1614841020)
        self.assertAlmostEqual(frame["timestamp"].tolist()[1], 1614841020.123)
        self.assertAlmostEqual(frame["timestamp"].tolist()[2], 1614841020.123456)

    def test_empty_file_returns_none(self):
        path = self.write("data.csv", self.HEADER)
        self.assertIsNone(pipeline._read_window_file(str(path), 0, 1800, chunksize=2))

    def test_zero_byte_file_returns_none(self):
        path = self.write("data.csv", "")
        self.assertIsNone(pipeline._read_window_file(str(path), 0, 1800, chunksize=2))

    def test_rows_outside_window_return_empty_frame_with_columns(self):
        path = self.write("data.csv", self.HEADER + "5000,svc,l,n,outside\n")
        frame = pipeline._read_window_file(str(path), 0, 1800, chunksize=2)
        self.assertTrue(frame.empty)
        self.assertIn("timestamp", frame.columns)
        self.assertIn("value", frame.columns)

    def test_duplicate_rows_are_preserved(self):
        rows = "100,svc,l,n,same\n100,svc,l,n,same\n"
        path = self.write("data.csv", self.HEADER + rows)
        frame = pipeline._read_window_file(str(path), 0, 1800, chunksize=1)
        self.assertEqual(len(frame), 2)

    def test_output_is_deterministic(self):
        rows = "".join(f"{ts},svc,l,n,v{ts}\n" for ts in range(0, 20, 2))
        path = self.write("data.csv", self.HEADER + rows)
        first = pipeline._read_window_file(str(path), 0, 1800, chunksize=3)
        second = pipeline._read_window_file(str(path), 0, 1800, chunksize=3)
        pd.testing.assert_frame_equal(first, second)


class LoadIncidentDataframesTests(TempCwdTestCase):
    def test_incident_date_derived_from_timestamp_or_override(self):
        self.assertEqual(pipeline._incident_date(1614841020), "2021_03_04")
        self.assertEqual(pipeline._incident_date(1614841020, "2021-03-04"), "2021_03_04")

    def test_unsupported_dataset_is_rejected(self):
        with self.assertRaises(ValueError):
            pipeline._dataset_telemetry_root("Unknown")

    def _make_day(self, day, *, log=True, metric=True, trace=True):
        if log:
            self.write(
                f"dataset/Bank/telemetry/{day}/log/log_service.csv",
                "log_id,timestamp,cmdb_id,log_name,value\n"
                f"l1,100,svc,n,{day}-log\n",
            )
        if metric:
            self.write(
                f"dataset/Bank/telemetry/{day}/metric/metric_container.csv",
                "timestamp,cmdb_id,kpi_name,value\n"
                f"100,dockerA,cpu,1.5\n100,dockerA,mem,2.5\n",
            )
        if trace:
            self.write(
                f"dataset/Bank/telemetry/{day}/trace/trace_span.csv",
                "timestamp,cmdb_id,parent_id,span_id,trace_id,duration\n"
                f"10000,svc,root,s1,{day}-trace,5\n",
            )

    def test_only_incident_partition_and_relevant_types_are_read(self):
        self._make_day("2021_03_04")
        self._make_day("2021_03_05")
        with mock.patch.object(
            pipeline, "_read_window_file",
            side_effect=lambda path, start, end, chunksize: pd.DataFrame({"timestamp": [100]}),
        ) as reader:
            pipeline.load_incident_dataframes("Bank", 1000, "2021_03_04", chunksize=2)
        paths = [call.args[0].replace("\\", "/") for call in reader.call_args_list]
        self.assertEqual(len(paths), 3)
        self.assertTrue(all("/2021_03_04/" in path for path in paths))
        self.assertFalse(any("2021_03_05" in path for path in paths))

    def test_telecom_does_not_read_log_partition(self):
        self.write(
            "dataset/Telecom/telemetry/2021_03_04/log/log_service.csv",
            "timestamp,value\n100,x\n",
        )
        self.write(
            "dataset/Telecom/telemetry/2021_03_04/metric/metric.csv",
            "timestamp,name,value\n100,cpu,1\n",
        )
        with mock.patch.object(
            pipeline, "_read_window_file",
            side_effect=lambda path, start, end, chunksize: pd.DataFrame({"timestamp": [100]}),
        ) as reader:
            pipeline.load_incident_dataframes("Telecom", 1000, "2021_03_04", chunksize=2)
        paths = [call.args[0].replace("\\", "/") for call in reader.call_args_list]
        self.assertTrue(any("/metric/" in path for path in paths))
        self.assertFalse(any("/log/" in path for path in paths))

    def test_missing_partition_raises(self):
        with self.assertRaises(FileNotFoundError):
            pipeline.load_incident_dataframes("Bank", 1000, "2099_01_01", chunksize=2)

    def test_chunksize_must_be_positive(self):
        with self.assertRaises(ValueError):
            pipeline.load_incident_dataframes("Bank", 1000, "2021_03_04", chunksize=0)

    def test_empty_categories_serialize_explicitly(self):
        (self.root / "dataset/Bank/telemetry/2021_03_04/log").mkdir(parents=True)
        incident = pipeline.load_incident_dataframes("Bank", 1000, "2021_03_04", chunksize=2)
        for data_type in ("log", "metric", "trace"):
            text, _ = pipeline.extract_period_data(incident[data_type], data_type, 1000)
            self.assertEqual(text, "DATA NOT AVAILABLE\n")

    def test_chunked_path_matches_r2_reference_path(self):
        # Two log files, mixed units, duplicates, Unicode, multiple KPIs and traces.
        self.write(
            "dataset/Bank/telemetry/2021_03_04/log/a.csv",
            "log_id,timestamp,cmdb_id,log_name,value\n"
            "l1,100,svc,n,first\n"
            "l2,100,svc,n,first\n"
            "l3,1799,svc,n,last-before-end\n"
            "l4,1800,svc,n,at-end\n",
        )
        self.write(
            "dataset/Bank/telemetry/2021_03_04/log/b.csv",
            "log_id,timestamp,cmdb_id,log_name,value\n"
            "l5,100.5,svc,n,故障-fractional\n",
        )
        self.write(
            "dataset/Bank/telemetry/2021_03_04/metric/metric_container.csv",
            "timestamp,cmdb_id,kpi_name,value\n"
            "100,dockerA,cpu,1.2345\n"
            "100,dockerA,mem,2.0\n"
            "200,dockerB,cpu,3.14159\n"
            "1800,dockerB,cpu,9.9\n",
        )
        self.write(
            "dataset/Bank/telemetry/2021_03_04/metric/metric_app.csv",
            "timestamp,rr,sr,cnt,mrt,tc\n"
            "100,99.0,98.0,10,12.5,ServiceTest1\n"
            "200,99.0,98.0,10,12.5,ServiceTest2\n",
        )
        self.write(
            "dataset/Bank/telemetry/2021_03_04/trace/trace_span.csv",
            "timestamp,cmdb_id,parent_id,span_id,trace_id,duration\n"
            "10000,svcA,root,a1,A,5.0\n"
            "20000,svcA,a1,a2,A,7.0\n"
            "40000,svcA,a1,a3,A,9.0\n"
            "70000,svcB,root,b1,B,3.0\n"
            "80000,svcB,b1,b2,B,4.0\n",
        )

        target = 1000
        reference, _, _ = pipeline.cache_df_dict("Bank")
        ref_log, _ = pipeline.extract_period_data(reference["2021_03_04"]["log"], "log", target, sample_interval=60)
        ref_trace, _ = pipeline.extract_period_data(reference["2021_03_04"]["trace"], "trace", target, sample_interval=60)
        ref_sel = set()
        ref_metric, ref_sel = pipeline.extract_period_data(
            reference["2021_03_04"]["metric"], "metric", target,
            sample_interval=60, selected_kpi=ref_sel,
        )

        incident = pipeline.load_incident_dataframes("Bank", target, "2021_03_04", chunksize=2)
        new_log, _ = pipeline.extract_period_data(incident["log"], "log", target, sample_interval=60)
        new_trace, _ = pipeline.extract_period_data(incident["trace"], "trace", target, sample_interval=60)
        new_sel = set()
        new_metric, new_sel = pipeline.extract_period_data(
            incident["metric"], "metric", target,
            sample_interval=60, selected_kpi=new_sel,
        )

        self.assertEqual(new_log, ref_log)
        self.assertEqual(new_trace, ref_trace)
        self.assertEqual(new_metric, ref_metric)
        self.assertEqual(new_sel, ref_sel)
        self.assertIn("故障-fractional", new_log)
        self.assertEqual(new_log.count("first"), 2)  # duplicates preserved
        self.assertNotIn("at-end", new_log)


if __name__ == "__main__":
    unittest.main()
