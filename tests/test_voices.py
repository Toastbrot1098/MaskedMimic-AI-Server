"""Tests for voice profile management."""
import io
import os
import numpy as np
import soundfile as sf
from server import voices


class TestSafePid:
    def test_alphanumeric(self):
        assert voices._safe("player123") == "player123"

    def test_special_chars_stripped(self):
        assert voices._safe("player!@#") == "player"

    def test_empty_returns_unknown(self):
        assert voices._safe("") == "unknown"

    def test_dash_underscore_kept(self):
        assert voices._safe("player-1_2") == "player-1_2"

    def test_mixed_special(self):
        assert voices._safe("abc!def@ghi") == "abcdefghi"

    def test_unicode_digits(self):
        # isalnum() accepts unicode digits
        assert voices._safe("player42") == "player42"


class TestClipManagement:
    def test_add_clip_and_seconds(self, tmp_path):
        original = voices.VOICES
        try:
            voices.VOICES = str(tmp_path)
            # Create a 1-second clip at 16kHz
            clip_data = np.zeros(16000, dtype=np.float32)
            buf = io.BytesIO()
            sf.write(buf, clip_data, 16000, format="WAV", subtype="PCM_16")
            wav_bytes = buf.getvalue()

            pid = "testplayer"
            path = voices.add_clip(pid, wav_bytes)
            assert os.path.exists(path)

            secs = voices.seconds(pid)
            assert abs(secs - 1.0) < 0.1
        finally:
            voices.VOICES = original

    def test_seconds_empty_player(self, tmp_path):
        original = voices.VOICES
        try:
            voices.VOICES = str(tmp_path)
            secs = voices.seconds("nonexistent")
            assert secs == 0.0
        finally:
            voices.VOICES = original

    def test_clip_paths_sorted(self, tmp_path):
        original = voices.VOICES
        try:
            voices.VOICES = str(tmp_path)
            clip_data = np.zeros(16000, dtype=np.float32)
            buf = io.BytesIO()
            sf.write(buf, clip_data, 16000, format="WAV", subtype="PCM_16")
            wav_bytes = buf.getvalue()

            pid = "testplayer"
            voices.add_clip(pid, wav_bytes)
            paths = voices.clip_paths(pid)
            assert len(paths) == 1
            assert paths[0].endswith(".wav")
        finally:
            voices.VOICES = original


class TestAnalyzeClip:
    def test_analyze_silent_clip_returns_none(self, tmp_path):
        # A silent clip should be filtered out (no speech detected)
        original = voices.VOICES
        try:
            voices.VOICES = str(tmp_path)
            clip_data = np.zeros(16000, dtype=np.float32)  # 1s of silence
            clip_path = os.path.join(str(tmp_path), "silent.wav")
            sf.write(clip_path, clip_data, 16000, format="WAV", subtype="PCM_16")

            result = voices.analyze_clip(clip_path)
            assert result is None  # No speech in silence
        finally:
            voices.VOICES = original

    def test_analyze_short_clip_returns_none(self, tmp_path):
        # Clips shorter than REF_RATE (1s) are rejected
        original = voices.VOICES
        try:
            voices.VOICES = str(tmp_path)
            clip_data = np.zeros(8000, dtype=np.float32)  # 0.5s
            clip_path = os.path.join(str(tmp_path), "short.wav")
            sf.write(clip_path, clip_data, 16000, format="WAV", subtype="PCM_16")

            result = voices.analyze_clip(clip_path)
            assert result is None
        finally:
            voices.VOICES = original