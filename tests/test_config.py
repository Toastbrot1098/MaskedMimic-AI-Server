"""Tests for configuration loading and defaults."""
import json
import os
from server.config import DEFAULTS, load
from server import config


class TestDefaults:
    def test_required_keys_present(self):
        required = ["host", "port", "tts_backend", "language", "whisper_model",
                    "ollama_url", "ollama_model", "piper_voices"]
        for key in required:
            assert key in DEFAULTS, f"Missing default key: {key}"

    def test_default_host_is_loopback(self):
        assert DEFAULTS["host"] == "127.0.0.1"

    def test_default_port(self):
        assert DEFAULTS["port"] == 8765

    def test_piper_voices_has_languages(self):
        assert "de" in DEFAULTS["piper_voices"]
        assert "en" in DEFAULTS["piper_voices"]

    def test_ollama_url_is_loopback(self):
        assert DEFAULTS["ollama_url"].startswith("http://127.0.0.1")


class TestLoad:
    def test_load_creates_config_if_missing(self, tmp_path):
        original = config.BASE
        try:
            config.BASE = str(tmp_path)
            cfg = load()
            config_path = os.path.join(str(tmp_path), "server_config.json")
            assert os.path.exists(config_path)
            with open(config_path, encoding="utf-8") as f:
                saved = json.load(f)
            assert saved["host"] == "127.0.0.1"
        finally:
            config.BASE = original

    def test_load_merges_existing_config(self, tmp_path):
        original = config.BASE
        try:
            config.BASE = str(tmp_path)
            config_path = os.path.join(str(tmp_path), "server_config.json")
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump({"port": 9999, "language": "en"}, f)
            cfg = load()
            assert cfg["port"] == 9999
            assert cfg["language"] == "en"
            # Defaults preserved for keys not in the file
            assert cfg["host"] == "127.0.0.1"
        finally:
            config.BASE = original

    def test_load_returns_dict(self, tmp_path):
        original = config.BASE
        try:
            config.BASE = str(tmp_path)
            cfg = load()
            assert isinstance(cfg, dict)
        finally:
            config.BASE = original