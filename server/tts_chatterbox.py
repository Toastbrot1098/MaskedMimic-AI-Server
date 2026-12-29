import numpy as np
import soundfile as sf

from .voices import reference_path


class ChatterboxBackend:
    """Laeuft nur in der Chatterbox-Umgebung (venv-cb). Klingt besser, braucht aber mehr VRAM und Zeit."""
    name = "chatterbox"

    def __init__(self, cfg):
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        self.cfg = cfg
        self.model = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
        self.sample_rate = self.model.sr
        self.refs = {}

    def has_voice(self, pid):
        return pid in self.refs

    def set_voice(self, pid, audio22k: np.ndarray):
        path = reference_path(pid)
        sf.write(path, audio22k, 22050)
        self.refs[pid] = path

    def synth(self, pid, text, language):
        wav = self.model.generate(
            text, language_id=language, audio_prompt_path=self.refs[pid],
            exaggeration=self.cfg["chatterbox_exaggeration"], cfg_weight=self.cfg["chatterbox_cfg_weight"])
        return wav.squeeze().cpu().numpy().astype(np.float32)