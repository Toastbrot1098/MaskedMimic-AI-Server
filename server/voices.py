import os, time
import numpy as np
import librosa, noisereduce as nr, soundfile as sf

from .config import BASE

VOICES = os.path.join(BASE, "voices")
REF_RATE = 22050
FRAME, HOP = 1024, 256
MIN_SEGMENT = 0.5        # kuerzere "Sprach"-Stuecke sind meist Klicks
MERGE_GAP = 0.35         # Pausen kuerzer als das (Sekunden) gehoeren zum selben Satzstueck
FLATNESS_MAX = 0.25      # Tastatur und Klicks sind breitbandig (hohe spektrale Flachheit), Sprache nicht


def _safe(pid):
    return "".join(c for c in pid if c.isalnum() or c in "-_") or "unknown"


def voice_dir(pid):
    return os.path.join(VOICES, _safe(pid))


def _dir(pid):
    path = os.path.join(voice_dir(pid), "clips")
    os.makedirs(path, exist_ok=True)
    return path


def add_clip(pid, wav_bytes: bytes) -> str:
    path = os.path.join(_dir(pid), "%d.wav" % int(time.time() * 1000))
    with open(path, "wb") as f:
        f.write(wav_bytes)
    return path


def clip_paths(pid):
    d = _dir(pid)
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".wav"))


def seconds(pid) -> float:
    total = 0.0
    for p in clip_paths(pid):
        try:
            info = sf.info(p)
            total += info.frames / info.samplerate
        except Exception:
            pass
    return total


def analyze_clip(path):
    """Bewertet einen Clip: wirft Klicks/Tastatur raus, schaetzt Rauschabstand, vergibt eine Punktzahl."""
    y, _ = librosa.load(path, sr=REF_RATE, mono=True)
    if len(y) < REF_RATE:
        return None
    rms = librosa.feature.rms(y=y, frame_length=FRAME, hop_length=HOP)[0]
    noise_rms = float(np.percentile(rms, 10)) + 1e-6

    # Woerter mit kurzen Pausen dazwischen zu einem Satzstueck verbinden, damit nur echte Einzel-Klicks rausfliegen
    merged = []
    for a, b in librosa.effects.split(y, top_db=40, frame_length=FRAME, hop_length=HOP):
        if merged and a - merged[-1][1] < MERGE_GAP * REF_RATE:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))

    kept, dropped = [], 0
    for a, b in merged:
        seg = y[a:b]
        if len(seg) / REF_RATE < MIN_SEGMENT:
            dropped += 1
            continue
        flat = float(np.mean(librosa.feature.spectral_flatness(y=seg, n_fft=FRAME, hop_length=HOP)))
        if flat > FLATNESS_MAX:
            dropped += 1
            continue
        kept.append((a, b))
    if not kept:
        return None

    speech = np.concatenate([y[a:b] for a, b in kept])
    speech_rms = float(np.sqrt(np.mean(speech ** 2))) + 1e-9
    snr = 20.0 * np.log10(speech_rms / noise_rms)
    seconds_kept = len(speech) / REF_RATE
    peak = float(np.max(np.abs(y)))
    score = snr + min(seconds_kept, 10.0) - (15.0 if peak > 0.99 else 0.0)
    return {"path": path, "y": y, "kept": kept, "snr": snr, "seconds": seconds_kept, "score": score, "dropped": dropped}


def noise_path(pid):
    return os.path.join(voice_dir(pid), "noise.wav")


def _save_noise_profile(pid, clips):
    """Sammelt die leisesten Stellen (Hintergrundrauschen des Mikros) fuer den Imperfektions-Modus."""
    parts, total = [], 0.0
    for c in clips[:3]:
        y = c["y"]
        rms = librosa.feature.rms(y=y, frame_length=FRAME, hop_length=HOP)[0]
        thr = np.percentile(rms, 20)
        for i, value in enumerate(rms):
            if value <= thr:
                parts.append(y[i * HOP:(i + 1) * HOP])
                total += HOP / REF_RATE
        if total >= 6.0:
            break
    if parts:
        noise = np.concatenate(parts)[: int(6 * REF_RATE)]
        sf.write(noise_path(pid), noise, REF_RATE)


def build_reference(pid, max_seconds=60):
    """Nimmt alle Clips, saeubert sie, filtert Klicks und waehlt die klarsten, bis max_seconds erreicht sind."""
    clips = [a for a in (analyze_clip(p) for p in clip_paths(pid)) if a]
    if not clips:
        return None, {}
    clips.sort(key=lambda c: c["score"], reverse=True)

    pieces, total, used = [], 0.0, 0
    gap = np.zeros(int(0.15 * REF_RATE), dtype=np.float32)
    for c in clips:
        y = nr.reduce_noise(y=c["y"], sr=REF_RATE, stationary=True, prop_decrease=0.8)
        for a, b in c["kept"]:
            pieces.append(y[a:b])
            pieces.append(gap)
            total += (b - a) / REF_RATE
        used += 1
        if total >= max_seconds:
            break

    audio = np.concatenate(pieces)[: int(max_seconds * REF_RATE)]
    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        audio = audio / peak * 0.9
    _save_noise_profile(pid, clips)
    info = {"clips_total": len(clips), "clips_used": used, "best_snr_db": round(float(clips[0]["snr"]), 1),
            "dropped_segments": int(sum(c["dropped"] for c in clips)), "reference_seconds": round(len(audio) / REF_RATE, 1)}
    return audio.astype(np.float32), info


def reference_path(pid):
    os.makedirs(voice_dir(pid), exist_ok=True)
    return os.path.join(voice_dir(pid), "reference.wav")