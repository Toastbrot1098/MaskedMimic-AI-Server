import os, re, threading, time, traceback
import numpy as np
import requests
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import Response

from . import audio, config, voices

cfg = config.load()
state = {"ready": False, "stt": False, "piper": False, "tts": False, "error": None, "backend": cfg["tts_backend"]}
whisper = None
piper = None
tts = None
gpu_lock = threading.Lock()
app = FastAPI(title="MaskedMimic AI Server")


def load_models():
    global whisper, piper, tts
    try:
        os.environ.setdefault("HF_HOME", os.path.join(config.BASE, "models", "hf"))
        from faster_whisper import WhisperModel
        whisper = WhisperModel(cfg["whisper_model"], device="cpu", compute_type="int8",
                               download_root=os.path.join(config.BASE, "models", "whisper"))
        state["stt"] = True
        try:
            from .tts_piper import PiperBackend
            piper = PiperBackend(cfg)
            state["piper"] = True
        except Exception as e:
            print("Piper nicht verfuegbar:", e)
        if cfg["tts_backend"] == "chatterbox":
            from .tts_chatterbox import ChatterboxBackend
            tts = ChatterboxBackend(cfg)
        else:
            from .tts_xtts import XttsBackend
            tts = XttsBackend(cfg)
        state["tts"] = True
        state["ready"] = True
        print("Server bereit (TTS: %s)" % tts.name)
    except Exception:
        state["error"] = traceback.format_exc()
        print(state["error"])


@app.on_event("startup")
def startup():
    threading.Thread(target=load_models, daemon=True).start()


@app.get("/health")
def health():
    info = dict(state)
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            info["vram_free_mb"] = int(free / 1e6)
            info["vram_total_mb"] = int(total / 1e6)
    except Exception:
        pass
    return info


@app.post("/stt")
async def stt(request: Request, language: str = None):
    if whisper is None:
        raise HTTPException(503, "STT noch nicht bereit")
    data, rate = audio.read_wav(await request.body())
    if rate != 16000:
        data = audio.resample(data, rate, 16000)
    t = time.time()
    segments, _ = whisper.transcribe(data, language=language or cfg["language"], beam_size=1, vad_filter=True)
    text = " ".join(s.text.strip() for s in segments).strip()
    return {"text": text, "seconds": round(time.time() - t, 2)}


@app.post("/chat")
async def chat(payload: dict):
    messages = []
    if payload.get("system"):
        messages.append({"role": "system", "content": payload["system"]})
    messages += payload.get("messages", [])
    body = {"model": payload.get("model", cfg["ollama_model"]), "messages": messages, "stream": False, "think": False, "keep_alive": cfg["ollama_keep_alive"],
            "options": {"temperature": payload.get("temperature", 0.7), "num_predict": payload.get("max_tokens", 120), "num_ctx": cfg["ollama_num_ctx"]}}
    t = time.time()
    try:
        r = requests.post(cfg["ollama_url"] + "/api/chat", json=body, timeout=120)
        r.raise_for_status()
    except Exception as e:
        raise HTTPException(502, "Ollama nicht erreichbar: %s" % e)
    text = r.json().get("message", {}).get("content", "")
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    return {"text": text, "seconds": round(time.time() - t, 2)}


@app.post("/voice/{pid}/clip")
async def voice_clip(pid: str, request: Request):
    data = await request.body()
    try:
        audio.read_wav(data)
    except Exception:
        raise HTTPException(400, "Kein gueltiges WAV")
    voices.add_clip(pid, data)
    return {"seconds": round(voices.seconds(pid), 1)}


@app.post("/voice/{pid}/build")
def voice_build(pid: str):
    if tts is None:
        raise HTTPException(503, "TTS noch nicht bereit")
    have = voices.seconds(pid)
    if have < cfg["min_voice_seconds"]:
        return {"ready": False, "seconds": round(have, 1), "needed": cfg["min_voice_seconds"]}
    ref, info = voices.build_reference(pid, cfg["max_voice_seconds"])
    if ref is None:
        return {"ready": False, "seconds": round(have, 1)}
    with gpu_lock:
        tts.set_voice(pid, ref)
    return dict(info, ready=True, seconds=round(have, 1))


@app.get("/voice/{pid}")
def voice_status(pid: str):
    return {"seconds": round(voices.seconds(pid), 1), "ready": bool(tts and tts.has_voice(pid))}


def add_imperfection(wav, pid, level):
    """Mischt das echte Hintergrundrauschen des Spielers leise unter die erzeugte Stimme."""
    path = voices.noise_path(pid)
    if level <= 0 or not os.path.exists(path):
        return wav
    import soundfile as sf
    noise, rate = sf.read(path, dtype="float32")
    noise = audio.resample(noise, rate, audio.OUT_RATE)
    if len(noise) < 100:
        return wav
    noise = np.tile(noise, int(np.ceil(len(wav) / len(noise))) + 1)
    start = np.random.randint(0, max(1, len(noise) - len(wav)))
    noise = noise[start:start + len(wav)]
    wav_rms = float(np.sqrt(np.mean(wav ** 2))) + 1e-9
    noise_rms = float(np.sqrt(np.mean(noise ** 2))) + 1e-9
    return wav + noise * (wav_rms * (0.05 + 0.25 * min(level, 1.0)) / noise_rms)


@app.post("/tts")
def tts_endpoint(payload: dict):
    text = (payload.get("text") or "").strip()
    pid = payload.get("player_id", "default")
    language = payload.get("language", cfg["language"])
    pause = float(payload.get("pause_seconds", cfg["pause_seconds"]))
    if not text:
        raise HTTPException(400, "Kein Text")

    use_clone = tts is not None and tts.has_voice(pid)
    if not use_clone and piper is None:
        raise HTTPException(503, "Keine Stimme verfuegbar")

    t = time.time()
    pieces = []
    for sentence in audio.split_sentences(text):
        if use_clone:
            with gpu_lock:
                wav = tts.synth(pid, sentence, language)
            wav = audio.resample(wav, tts.sample_rate, audio.OUT_RATE)
        else:
            wav = piper.synth(sentence)
        pieces.append(wav)
        pieces.append(audio.silence(pause))
    out = np.concatenate(pieces[:-1]) if len(pieces) > 1 else pieces[0]
    if use_clone:
        out = add_imperfection(out, pid, float(payload.get("imperfection", cfg["imperfection"])))
    headers = {"X-Voice": "clone" if use_clone else "piper", "X-Seconds": str(round(time.time() - t, 2))}
    return Response(content=audio.to_wav_bytes(out), media_type="audio/wav", headers=headers)