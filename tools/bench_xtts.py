"""Benchmark Teil 2: XTTS-v2 Stimmenklon auf der GPU (Deutsch)."""
import os, time, wave
os.environ["COQUI_TOS_AGREED"] = "1"   # Lopix hat der nicht-kommerziellen Lizenz (CPML) zugestimmt
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["TTS_HOME"] = os.path.join(BASE, "models", "tts")
REF = os.path.join(BASE, "samples", "ref_voice.wav")
OUT = os.path.join(BASE, "samples", "out")
os.makedirs(OUT, exist_ok=True)

import torch, soundfile as sf, numpy as np
from TTS.api import TTS

print("GPU:", torch.cuda.get_device_name(0), "| frei/gesamt MB:", [int(x/1e6) for x in torch.cuda.mem_get_info()])
t = time.time()
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cuda")
print("Modell geladen in %.1fs | VRAM belegt: %d MB" % (time.time() - t, torch.cuda.memory_allocated() / 1e6))

sentences = [
    "Hey, ich habe da hinten etwas gefunden, kommt mal her.",
    "Ich glaube, hier drin ist es nicht sicher. Lasst uns lieber zurück zum Schiff gehen.",
    "Wartet mal, habt ihr das auch gehört? Da war eben ein Geräusch.",
]

# Warmup, dann Messung mit vollstaendiger Datei
tts.tts("Test.", speaker_wav=REF, language="de")
for i, s in enumerate(sentences):
    torch.cuda.synchronize(); t = time.time()
    path = os.path.join(OUT, "xtts_%d.wav" % i)
    tts.tts_to_file(text=s, speaker_wav=REF, language="de", file_path=path)
    torch.cuda.synchronize(); took = time.time() - t
    data, rate = sf.read(path)
    dur = len(data) / rate
    print("Satz %d: %.1fs Audio in %.2fs (Echtzeitfaktor %.2f) -> %s" % (i, dur, took, took / dur, path))

# Streaming: Zeit bis zum ersten Audio-Stueck
model = tts.synthesizer.tts_model
t = time.time()
latent, emb = model.get_conditioning_latents(audio_path=[REF])
print("Stimm-Latent aus 30s Probe berechnet in %.2fs (einmalig pro Spieler)" % (time.time() - t))
torch.cuda.synchronize(); t = time.time()
first = None; total = 0
for chunk in model.inference_stream(sentences[1], "de", latent, emb):
    if first is None:
        torch.cuda.synchronize(); first = time.time() - t
    total += len(chunk)
torch.cuda.synchronize()
print("Streaming: erstes Audio nach %.2fs, gesamt %.2fs fuer %.1fs Audio" % (first, time.time() - t, total / 24000))
print("Spitzen-VRAM (PyTorch): %d MB" % (torch.cuda.max_memory_allocated() / 1e6))
print("FERTIG")