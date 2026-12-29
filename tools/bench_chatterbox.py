"""Benchmark Teil 3: Chatterbox (MIT) mit deiner Stimmprobe, Deutsch."""
import os, time
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(BASE, "samples", "ref_voice_clean.wav")
OUT = os.path.join(BASE, "samples", "out")

import torch, torchaudio as ta
print("GPU:", torch.cuda.get_device_name(0))
t = time.time()
try:
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    model = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
    multilingual = True
except Exception as e:
    print("Multilingual nicht verfuegbar:", repr(e)[:300])
    from chatterbox.tts import ChatterboxTTS
    model = ChatterboxTTS.from_pretrained(device="cuda")
    multilingual = False
print("Modell geladen in %.1fs | multilingual=%s | VRAM belegt: %d MB" % (time.time() - t, multilingual, torch.cuda.memory_allocated() / 1e6))

sentences = [
    "Hey, kommt mal her! Ich habe da hinten etwas gefunden.",
    "Wartet mal, habt ihr das auch gehört? Da war eben ein Geräusch.",
]
settings = {"norm": dict(exaggeration=0.5, cfg_weight=0.5), "lebendig": dict(exaggeration=0.8, cfg_weight=0.3)}
model.generate("Test.", **({"language_id": "de"} if multilingual else {}), audio_prompt_path=REF)  # Warmup
for sname, kw in settings.items():
    for i, s in enumerate(sentences):
        torch.cuda.synchronize(); t = time.time()
        args = dict(audio_prompt_path=REF, **kw)
        if multilingual:
            args["language_id"] = "de"
        wav = model.generate(s, **args)
        torch.cuda.synchronize(); took = time.time() - t
        dur = wav.shape[-1] / model.sr
        ta.save(os.path.join(OUT, "cb_%s_%d.wav" % (sname, i)), wav.cpu(), model.sr)
        print("%s Satz %d: %.1fs Audio in %.2fs (Echtzeitfaktor %.2f)" % (sname, i, dur, took, took / dur))
print("Spitzen-VRAM (PyTorch): %d MB" % (torch.cuda.max_memory_allocated() / 1e6))
print("FERTIG")