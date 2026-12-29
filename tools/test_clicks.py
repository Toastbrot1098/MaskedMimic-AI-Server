import numpy as np, librosa, soundfile as sf, os, tempfile
from server import voices
y, _ = librosa.load("samples/ref_voice.wav", sr=22050, mono=True)
rng = np.random.default_rng(1)
# Stille einfuegen und dort "Tastaturklicks" platzieren (kurze, breitbandige Impulse)
silence = np.zeros(22050 * 3, dtype=np.float32) + rng.normal(0, 0.0005, 22050 * 3).astype(np.float32)
for t in (0.3, 0.9, 1.4, 2.1, 2.6):
    i = int(t * 22050); n = int(0.02 * 22050)
    silence[i:i+n] += (rng.normal(0, 0.25, n) * np.exp(-np.linspace(0, 6, n))).astype(np.float32)
test = np.concatenate([y[: 22050 * 8], silence, y[22050 * 8: 22050 * 14]])
p = os.path.join(tempfile.gettempdir(), "click_test.wav"); sf.write(p, test, 22050)
a = voices.analyze_clip(p)
print("Segmente behalten:", len(a["kept"]), "| verworfen:", a["dropped"], "| Sprache: %.1fs von %.1fs" % (a["seconds"], len(test) / 22050))
for s, e in a["kept"]:
    print("  behalten: %.1fs - %.1fs" % (s / 22050, e / 22050))