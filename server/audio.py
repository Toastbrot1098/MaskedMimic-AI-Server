import io, re
from math import gcd
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

OUT_RATE = 24000


def read_wav(data: bytes):
    audio, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio, rate


def to_wav_bytes(audio: np.ndarray, rate: int = OUT_RATE) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.clip(audio, -1.0, 1.0), rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def resample(audio: np.ndarray, src: int, dst: int = OUT_RATE) -> np.ndarray:
    if src == dst:
        return audio
    g = gcd(src, dst)
    return resample_poly(audio, dst // g, src // g).astype(np.float32)


def split_sentences(text: str):
    parts = re.split(r"(?<=[.!?\u2026])\s+", text.strip())
    return [p for p in parts if p]


def silence(seconds: float, rate: int = OUT_RATE) -> np.ndarray:
    return np.zeros(int(seconds * rate), dtype=np.float32)