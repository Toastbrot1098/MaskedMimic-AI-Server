"""Benchmark Teil 1: Whisper (CPU) auf der Stimmprobe und Piper (CPU) als Einfach-Stimme."""
import os, sys, time, wave
import soundfile as sf

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE = os.path.join(BASE, "samples", "ref_voice.wav")
OUT = os.path.join(BASE, "samples", "out")
os.makedirs(OUT, exist_ok=True)

print("=== Whisper (faster-whisper, CPU, int8), Deutsch ===")
from faster_whisper import WhisperModel
for name in ("small",):
    t = time.time()
    model = WhisperModel(name, device="cpu", compute_type="int8", download_root=os.path.join(BASE, "models", "whisper"))
    load = time.time() - t
    t = time.time()
    segments, info = model.transcribe(SAMPLE, language="de", beam_size=1, vad_filter=True)
    text = " ".join(s.text.strip() for s in segments)
    dur = time.time() - t
    print("[%s] Laden %.1fs, Transkription von 30s Audio in %.1fs" % (name, load, dur))
    print("   Text:", text[:400])

print()
print("=== Piper (CPU), Deutsch ===")
from piper import PiperVoice
voice_path = os.path.join(BASE, "models", "piper", "de_DE-thorsten-medium.onnx")
voice = PiperVoice.load(voice_path)
sentences = [
    "Hey, ich habe da hinten etwas gefunden, kommt mal her.",
    "Ich glaube, hier drin ist es nicht sicher. Lasst uns lieber zurück zum Schiff gehen.",
]
for i, s in enumerate(sentences):
    t = time.time()
    path = os.path.join(OUT, "piper_%d.wav" % i)
    with wave.open(path, "wb") as wf:
        voice.synthesize_wav(s, wf)
    took = time.time() - t
    data, rate = sf.read(path)
    print("Satz %d: %.1fs Audio in %.2fs erzeugt (Echtzeitfaktor %.2f) -> %s" % (i, len(data)/rate, took, took/(len(data)/rate), path))
