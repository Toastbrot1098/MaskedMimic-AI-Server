"""Tests for audio processing functions."""
import io
import numpy as np
import soundfile as sf
from server.audio import read_wav, to_wav_bytes, resample, split_sentences, silence, OUT_RATE


class TestSplitSentences:
    def test_basic_two_sentences(self):
        assert split_sentences("Hello. World.") == ["Hello.", "World."]

    def test_no_punctuation(self):
        assert split_sentences("Hello world") == ["Hello world"]

    def test_empty_string(self):
        assert split_sentences("") == []

    def test_mixed_punctuation(self):
        result = split_sentences("First sentence! Second one? Third.")
        assert result == ["First sentence!", "Second one?", "Third."]

    def test_ellipsis(self):
        result = split_sentences("Wait… really?")
        assert result == ["Wait…", "really?"]

    def test_trailing_space(self):
        assert split_sentences("Hello. ") == ["Hello."]

    def test_single_sentence_no_dot(self):
        assert split_sentences("No punctuation here") == ["No punctuation here"]


class TestSilence:
    def test_one_second(self):
        s = silence(1.0)
        assert len(s) == OUT_RATE

    def test_half_second(self):
        s = silence(0.5)
        assert len(s) == OUT_RATE // 2

    def test_zero(self):
        s = silence(0.0)
        assert len(s) == 0

    def test_all_zeros(self):
        s = silence(0.3)
        assert np.all(s == 0.0)


class TestWavRoundtrip:
    def test_write_and_read(self):
        t = np.linspace(0, 1, OUT_RATE, endpoint=False)
        audio = np.sin(2 * np.pi * 440 * t).astype(np.float32)
        wav_bytes = to_wav_bytes(audio)
        recovered, rate = read_wav(wav_bytes)
        assert rate == OUT_RATE
        assert len(recovered) == len(audio)
        # PCM_16 quantization introduces small error
        assert np.allclose(recovered, audio, atol=1e-3)

    def test_stereo_to_mono(self):
        # Create stereo audio
        t = np.linspace(0, 1, OUT_RATE // 2, endpoint=False)
        left = np.sin(2 * np.pi * 440 * t).astype(np.float32)
        right = np.sin(2 * np.pi * 880 * t).astype(np.float32)
        stereo = np.stack([left, right], axis=1)
        buf = io.BytesIO()
        sf.write(buf, stereo, OUT_RATE, format="WAV", subtype="PCM_16")
        mono, rate = read_wav(buf.getvalue())
        assert mono.ndim == 1
        assert len(mono) == len(stereo)


class TestResample:
    def test_same_rate_returns_input(self):
        audio = np.zeros(100, dtype=np.float32)
        result = resample(audio, 24000, 24000)
        assert result is audio

    def test_downsample_length(self):
        audio = np.zeros(24000, dtype=np.float32)  # 1s at 24kHz
        result = resample(audio, 24000, 16000)
        # Should be approximately 1s at 16kHz = 16000 samples
        assert abs(len(result) - 16000) < 50

    def test_upsample_length(self):
        audio = np.zeros(16000, dtype=np.float32)  # 1s at 16kHz
        result = resample(audio, 16000, 24000)
        assert abs(len(result) - 24000) < 50