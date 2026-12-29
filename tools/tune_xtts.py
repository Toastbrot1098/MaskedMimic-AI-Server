"""Stimmvarianten von XTTS-v2: gleiche Saetze, verschiedene Referenz-Aufbereitung und Einstellungen."""
import os, time
os.environ["COQUI_TOS_AGREED"] = "1"
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(BASE, "samples", "ref_voice.wav")
CLEAN = os.path.join(BASE, "samples", "ref_voice_clean.wav")
OUT = os.path.join(BASE, "samples", "out")

import numpy as np, librosa, soundfile as sf, torch, noisereduce as nr
from TTS.api import TTS

# --- Referenz saeubern: Rauschen mindern, lange Pausen kuerzen, Pegel normalisieren
y, sr = librosa.load(REF, sr=22050, mono=True)
y = nr.reduce_noise(y=y, sr=sr, stationary=True, prop_decrease=0.8)
parts = librosa.effects.split(y, top_db=35, frame_length=1024, hop_length=256)
gap = np.zeros(int(0.15 * sr), dtype=np.float32)
y2 = np.concatenate([np.concatenate([y[a:b], gap]) for a, b in parts])
y2 = y2 / max(1e-6, np.max(np.abs(y2))) * 0.9
sf.write(CLEAN, y2, sr)
print("Referenz: %.1fs -> bereinigt %.1fs" % (len(y) / sr, len(y2) / sr))

tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cuda")
model = tts.synthesizer.tts_model

sentences = [
    "Hey, kommt mal her! Ich habe da hinten etwas gefunden.",
    "Wartet mal, habt ihr das auch gehört? Da war eben ein Geräusch.",
]

variants = {
    "A_basis":      dict(ref=REF,   chunk=6,  temp=0.75, top_p=0.85, top_k=50, rep=5.0),
    "B_sauber":     dict(ref=CLEAN, chunk=6,  temp=0.65, top_p=0.85, top_k=50, rep=5.0),
    "C_lebendig":   dict(ref=CLEAN, chunk=6,  temp=0.90, top_p=0.95, top_k=80, rep=4.0),
    "D_stabil":     dict(ref=CLEAN, chunk=10, temp=0.45, top_p=0.80, top_k=30, rep=5.0),
    "E_kurzchunks": dict(ref=CLEAN, chunk=3,  temp=0.75, top_p=0.90, top_k=60, rep=5.0),
}
for name, v in variants.items():
    t = time.time()
    latent, emb = model.get_conditioning_latents(audio_path=[v["ref"]], gpt_cond_len=30, gpt_cond_chunk_len=v["chunk"], max_ref_length=60)
    for i, s in enumerate(sentences):
        out = model.inference(s, "de", latent, emb, temperature=v["temp"], top_p=v["top_p"], top_k=v["top_k"],
                              repetition_penalty=v["rep"], length_penalty=1.0, speed=1.0, enable_text_splitting=False)
        sf.write(os.path.join(OUT, "tune_%s_%d.wav" % (name, i)), np.asarray(out["wav"], dtype=np.float32), 24000)
    print("%s fertig in %.1fs" % (name, time.time() - t))
print("FERTIG")