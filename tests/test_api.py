"""Tests for the FastAPI endpoints.

These tests verify the API surface without requiring AI models to be loaded.
The startup event is not triggered (no context manager), so models stay
unloaded and we can test error paths deterministically.
"""
import io
import numpy as np
import soundfile as sf
from unittest.mock import patch
from fastapi.testclient import TestClient
from server.app import app
from server import voices, app as app_module

client = TestClient(app)


class TestHealth:
    def test_health_returns_200(self):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_has_expected_fields(self):
        response = client.get("/health")
        data = response.json()
        assert "ready" in data
        assert "stt" in data
        assert "tts" in data
        assert "piper" in data
        assert "backend" in data

    def test_health_not_ready_without_models(self):
        response = client.get("/health")
        data = response.json()
        # Models are not loaded in tests, so ready should be False
        assert data["ready"] is False


class TestStt:
    def test_stt_not_ready_returns_503(self):
        # Without models loaded, STT should return 503
        response = client.post("/stt", content=b"dummy")
        assert response.status_code == 503


class TestTts:
    def test_tts_no_text_returns_400(self):
        response = client.post("/tts", json={"text": ""})
        assert response.status_code == 400

    def test_tts_missing_text_returns_400(self):
        response = client.post("/tts", json={})
        assert response.status_code == 400

    def test_tts_no_voice_available_returns_503(self):
        # Without models or voice profiles, TTS should return 503
        response = client.post("/tts", json={"text": "Hello"})
        assert response.status_code == 503


class TestVoiceEndpoints:
    def test_voice_status_unknown_player(self, tmp_path):
        original = voices.VOICES
        try:
            voices.VOICES = str(tmp_path)
            response = client.get("/voice/unknownplayer")
            assert response.status_code == 200
            data = response.json()
            assert "seconds" in data
            assert "ready" in data
            assert data["seconds"] == 0.0
            assert data["ready"] is False
        finally:
            voices.VOICES = original

    def test_voice_clip_invalid_wav_returns_400(self):
        response = client.post("/voice/testplayer/clip", content=b"not a wav file")
        assert response.status_code == 400

    def test_voice_clip_valid_wav(self, tmp_path):
        # Monkeypatch VOICES to use a temp directory
        original = voices.VOICES
        try:
            voices.VOICES = str(tmp_path)
            # Create a valid WAV clip
            clip_data = np.zeros(16000, dtype=np.float32)
            buf = io.BytesIO()
            sf.write(buf, clip_data, 16000, format="WAV", subtype="PCM_16")
            wav_bytes = buf.getvalue()

            response = client.post("/voice/testplayer/clip", content=wav_bytes)
            assert response.status_code == 200
            data = response.json()
            assert "seconds" in data
            assert data["seconds"] >= 0
        finally:
            voices.VOICES = original

    def test_voice_build_not_ready_returns_503(self, tmp_path):
        # Without TTS models, build should return 503
        original = voices.VOICES
        try:
            voices.VOICES = str(tmp_path)
            response = client.post("/voice/testplayer/build")
            assert response.status_code == 503
        finally:
            voices.VOICES = original


class TestChat:
    def test_chat_ollama_unreachable_returns_502(self):
        # Mock requests.post to simulate Ollama being unreachable
        with patch("server.app.requests.post") as mock_post:
            mock_post.side_effect = ConnectionError("Connection refused")
            response = client.post("/chat", json={"messages": [{"role": "user", "content": "Hi"}]})
            assert response.status_code == 502

    def test_chat_returns_text_when_ollama_available(self):
        # Mock a successful Ollama response
        with patch("server.app.requests.post") as mock_post:
            mock_response = mock_post.return_value
            mock_response.json.return_value = {"message": {"content": "Hello there!"}}
            mock_response.raise_for_status.return_value = None
            response = client.post("/chat", json={"messages": [{"role": "user", "content": "Hi"}]})
            assert response.status_code == 200
            data = response.json()
            assert data["text"] == "Hello there!"