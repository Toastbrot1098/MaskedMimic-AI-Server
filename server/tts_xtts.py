import os
import numpy as np
import soundfile as sf

from .voices import reference_path


class XttsBackend:
    name = "xtts"
    sample_rate = 24000

    def __init__(self, cfg):
        os.environ.setdefault("COQUI_TOS_AGREED", "1")  # Lizenz (CPML, nicht-kommerziell) wurde vom Nutzer akzeptiert
        from TTS.api import TTS
        self.cfg = cfg
        self.tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cuda")
        self.model = self.tts.synthesizer.tts_model
        self.latents = {}

    def has_voice(self, pid):
        return pid in self.latents

    def set_voice(self, pid, audio22k: np.ndarray):
        path = reference_path(pid)
        sf.write(path, audio22k, 22050)
        latent, emb = self.model.get_conditioning_latents(
            audio_path=[path], gpt_cond_len=30,
            gpt_cond_chunk_len=int(self.cfg["xtts_cond_chunk_len"]), max_ref_length=int(self.cfg["max_voice_seconds"]))
        self.latents[pid] = (latent, emb)

    def synth(self, pid, text, language):
        latent, emb = self.latents[pid]
        out = self.model.inference(
            text, language, latent, emb,
            temperature=self.cfg["xtts_temperature"], top_p=self.cfg["xtts_top_p"], top_k=int(self.cfg["xtts_top_k"]),
            repetition_penalty=self.cfg["xtts_repetition_penalty"], length_penalty=1.0, speed=1.0,
            enable_text_splitting=False)
        return np.asarray(out["wav"], dtype=np.float32)