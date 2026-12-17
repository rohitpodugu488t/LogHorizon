"""Configuration loading tests for rca.api_router.

The module loads a configuration at import time, so bootstrap a harmless
temporary configuration before importing it. These tests never read the
developer's real config.json or API key.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path

_BOOTSTRAP_DIR = tempfile.TemporaryDirectory(prefix="loghorizon-config-bootstrap-")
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

from rca import api_router  # noqa: E402  (must follow the bootstrap above)


class ApiRouterConfigTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="loghorizon-config-test-")
        self.addCleanup(self._tmp.cleanup)
        self._original_config_path = os.environ.get("API_CONFIG_PATH")
        self._original_api_key = os.environ.get("SUBQ_API_KEY")
        self.addCleanup(self._restore_env, "API_CONFIG_PATH", self._original_config_path)
        self.addCleanup(self._restore_env, "SUBQ_API_KEY", self._original_api_key)
        os.environ.pop("SUBQ_API_KEY", None)
        self.config_path = Path(self._tmp.name) / "config.json"

    @staticmethod
    def _restore_env(name, value):
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value

    def _write_config(self, payload, *, bom=False):
        self.config_path.write_text(
            json.dumps(payload),
            encoding="utf-8-sig" if bom else "utf-8",
        )
        return str(self.config_path)

    @staticmethod
    def _valid_payload(**overrides):
        section = {
            "model": "subq-savant-1.4",
            "api_key": "test-key",
            "base_url": "https://api.subq.ai/v1",
            "temperature": 1.0,
        }
        section.update(overrides)
        return {"subq": section}

    def test_loads_valid_configuration(self):
        path = self._write_config(self._valid_payload())
        loaded = api_router._load_config(path)
        self.assertEqual(loaded["MODEL"], "subq-savant-1.4")
        self.assertEqual(loaded["API_KEY"], "test-key")
        self.assertEqual(loaded["API_BASE"], "https://api.subq.ai/v1")
        self.assertEqual(loaded["REASONING_EFFORT"], "high")
        self.assertNotIn("TEMPERATURE", loaded)

    def test_loads_configuration_with_bom(self):
        path = self._write_config(self._valid_payload(), bom=True)
        self.assertEqual(api_router._load_config(path)["MODEL"], "subq-savant-1.4")

    def test_loads_legacy_gemini3pro_section(self):
        path = self._write_config(
            {"gemini3pro": self._valid_payload()["subq"]}
        )
        self.assertEqual(api_router._load_config(path)["MODEL"], "subq-savant-1.4")

    def test_prefers_subq_section_over_legacy_section(self):
        payload = {
            "subq": dict(self._valid_payload()["subq"], model="new-model"),
            "gemini3pro": dict(self._valid_payload()["subq"], model="old-model"),
        }
        path = self._write_config(payload)
        self.assertEqual(api_router._load_config(path)["MODEL"], "new-model")

    def test_missing_configuration_file(self):
        missing = Path(self._tmp.name) / "does-not-exist.json"
        with self.assertRaises(api_router.ConfigError) as raised:
            api_router._load_config(str(missing))
        self.assertIn("Configuration file not found", str(raised.exception))
        self.assertIn(str(missing), str(raised.exception))

    def test_malformed_json(self):
        self.config_path.write_text("{ this is not json", encoding="utf-8")
        with self.assertRaises(api_router.ConfigError) as raised:
            api_router._load_config(str(self.config_path))
        self.assertIn("not valid JSON", str(raised.exception))

    def test_top_level_value_must_be_object(self):
        self.config_path.write_text("[1, 2, 3]", encoding="utf-8")
        with self.assertRaises(api_router.ConfigError) as raised:
            api_router._load_config(str(self.config_path))
        self.assertIn("must contain a JSON object", str(raised.exception))

    def test_missing_model_section(self):
        path = self._write_config({"some_other_provider": {"model": "x"}})
        with self.assertRaises(api_router.ConfigError) as raised:
            api_router._load_config(path)
        self.assertIn("No model configuration found", str(raised.exception))

    def test_missing_api_key(self):
        payload = self._valid_payload()
        del payload["subq"]["api_key"]
        path = self._write_config(payload)
        with self.assertRaises(api_router.ConfigError) as raised:
            api_router._load_config(path)
        self.assertIn("SUBQ_API_KEY", str(raised.exception))

    def test_placeholder_api_key_is_rejected(self):
        path = self._write_config(self._valid_payload(api_key="YOUR_SUBQ_API_KEY"))
        with self.assertRaises(api_router.ConfigError):
            api_router._load_config(path)

    def test_missing_model_name(self):
        path = self._write_config(self._valid_payload(model="  "))
        with self.assertRaises(api_router.ConfigError) as raised:
            api_router._load_config(path)
        self.assertIn("Model name is not configured", str(raised.exception))

    def test_environment_variable_api_key(self):
        os.environ["SUBQ_API_KEY"] = "env-test-key"
        payload = self._valid_payload(api_key="file-test-key")
        path = self._write_config(payload)
        self.assertEqual(api_router._load_config(path)["API_KEY"], "env-test-key")

    def test_environment_variable_api_key_without_file_key(self):
        os.environ["SUBQ_API_KEY"] = "env-only-key"
        payload = self._valid_payload()
        del payload["subq"]["api_key"]
        path = self._write_config(payload)
        self.assertEqual(api_router._load_config(path)["API_KEY"], "env-only-key")

    def test_absolute_config_path_from_environment(self):
        path = self._write_config(self._valid_payload())
        os.environ["API_CONFIG_PATH"] = path
        self.assertEqual(api_router._load_config()["MODEL"], "subq-savant-1.4")

    def test_relative_config_path_from_environment(self):
        path = self._write_config(self._valid_payload())
        relative = os.path.relpath(path, api_router._REPO_ROOT)
        os.environ["API_CONFIG_PATH"] = relative
        self.assertEqual(api_router._load_config()["MODEL"], "subq-savant-1.4")

    def test_config_path_with_spaces(self):
        spaced_dir = Path(self._tmp.name) / "config dir with spaces"
        spaced_dir.mkdir()
        spaced = spaced_dir / "config.json"
        spaced.write_text(json.dumps(self._valid_payload()), encoding="utf-8")
        self.assertEqual(api_router._load_config(str(spaced))["MODEL"], "subq-savant-1.4")

    def test_example_config_has_no_bom_and_is_valid_json(self):
        path = Path(api_router._REPO_ROOT) / "config.example.json"
        raw = path.read_bytes()
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
        parsed = json.loads(raw.decode("utf-8"))
        self.assertEqual(parsed["subq"]["model"], "subq-savant-1.4")

    def test_client_initialization_without_network(self):
        from openai import OpenAI

        client = api_router._create_client(
            {
                "MODEL": "subq-savant-1.4",
                "API_KEY": "test-key",
                "API_BASE": "http://127.0.0.1:9/v1",
                "REASONING_EFFORT": "high",
            }
        )
        self.assertIsInstance(client, OpenAI)
        self.assertEqual(str(client.base_url).rstrip("/"), "http://127.0.0.1:9/v1")

    def test_errors_do_not_leak_api_key(self):
        secret = "sk-test-secret-that-must-not-leak"
        path = self._write_config({"subq": {"api_key": secret, "model": ""}})
        with self.assertRaises(api_router.ConfigError) as raised:
            api_router._load_config(path)
        self.assertNotIn(secret, str(raised.exception))


if __name__ == "__main__":
    unittest.main()
