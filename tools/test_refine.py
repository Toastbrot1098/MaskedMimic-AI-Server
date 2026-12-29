import numpy as np, time
from server import voices
for pid in ("lopix", "fritzeflink"):
    t = time.time()
    audio, info = voices.build_reference(pid, 60)
    print(pid, "->", info, "(%.1fs)" % (time.time() - t))
import os
print("noise.wav vorhanden:", os.path.exists(voices.noise_path("lopix")))
from server.app import add_imperfection
wav = (np.random.randn(48000) * 0.1).astype(np.float32)
out = add_imperfection(wav, "lopix", 0.5)
print("Imperfektion: Differenz-RMS %.4f (Signal-RMS %.4f)" % (np.sqrt(np.mean((out - wav) ** 2)), np.sqrt(np.mean(wav ** 2))))