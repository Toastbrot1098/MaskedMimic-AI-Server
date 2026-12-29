import io, os, wave
import numpy as np
import soundfile as sf

from .config import BASE
from .audio import resample, OUT_RATE


class PiperBackend:
    """Schnelle Einfach-Stimme auf der CPU (Standard, solange keine Stimme geklont ist)."""
    name = "piper"

    def __init__(self, cfg):
        from piper import PiperVoice
        voices = cfg["piper_voices"]
        name = voices.get(cfg["language"], voices["en"])
        model = os.path.join(BASE, "models", "piper", name + ".onnx")
        self.voice = PiperVoice.load(model)

    def synth(self, text: str) -> np.ndarray:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            self.voice.synthesize_wav(text, wf)
        buf.seek(0)
        audio, rate = sf.read(buf, dtype="float32")
        return resample(audio, rate, OUT_RATE)