import json, os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULTS = {
    "host": "127.0.0.1",
    "port": 8765,
    "tts_backend": "xtts",          # "xtts" oder "chatterbox"
    "language": "de",
    "pause_seconds": 0.35,
    "imperfection": 0.0,           # Pause zwischen Saetzen
    "min_voice_seconds": 10,         # ab so viel Sprachmaterial wird eine Stimme geklont
    "max_voice_seconds": 60,
    "whisper_model": "small",
    "ollama_url": "http://127.0.0.1:11434",
    "ollama_model": "llama3.2:3b",
    "ollama_num_ctx": 2048,
    "ollama_keep_alive": "30m",
    "xtts_temperature": 0.65,
    "xtts_top_p": 0.9,
    "xtts_top_k": 50,
    "xtts_repetition_penalty": 5.0,
    "xtts_cond_chunk_len": 4,
    "chatterbox_exaggeration": 0.6,
    "chatterbox_cfg_weight": 0.35,
    "piper_voices": {"de": "de_DE-thorsten-medium", "en": "en_US-lessac-medium"},
}


def load():
    path = os.path.join(BASE, "server_config.json")
    cfg = dict(DEFAULTS)
    if os.path.exists(path):
        with open(path, encoding="utf-8-sig") as f:
            cfg.update(json.load(f))
    else:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(DEFAULTS, f, indent=2)
    return cfg