# MaskedMimic AI Server

Lokaler Server für die [MaskedMimic](https://github.com/Toastbrot1098/MaskedMimic)-Mod: Sprachverstehen (STT), Chat (Ollama) und Stimmenklonung (TTS) — alles läuft **nur auf dem eigenen Computer**.

## Was dies ist

Der AI-Server ist die zweite Hälfte der MaskedMimic-Mod. Die C#-Mod (im Haupt-Repo) fängt Sprach-Clips der Spieler ab und sendet sie an den Host. Der Host schickt sie an diesen lokalen Server, der daraus eine geklonte Stimme erzeugt. Nur der Host braucht ihn: erst den Server starten (`run_server.bat`), dann das Spiel. Die Mod sucht ihn nur auf demselben Rechner.

**Wichtig:** Dieser Server wird von der Mod **nur über Loopback-Adressen** (`127.0.0.1`, `localhost`, `::1`) erreicht. Die Mod (`AiClient.cs`) und der Server (`main.py`) prüfen das beide Seiten im Code. Audio verlässt diesen Computer nicht — es gibt keine Telemetrie, keine Uploads an Dritte, keine Internet-Verbindungen außer dem einmaligen Model-Download von Hugging Face.

## Englisch (für Moderatoren)

This is the local AI server for the MaskedMimic mod. It runs speech-to-text (faster-whisper), chat (Ollama) and voice cloning (XTTS-v2 or Chatterbox, Piper as fallback) — **all on your own machine only**.

- The mod only talks to this server over **loopback addresses** (`127.0.0.1`/`localhost`/`::1`), enforced in code on both sides (`AiClient.cs` in the mod, `main.py` here).
- Voice clips travel **player → host** over the game's own multiplayer connection (same as normal voice chat; may cross the internet like Steam does). They never go to any third-party server.
- The server **never sends audio anywhere**. The only network traffic is a one-time model download from Hugging Face.
- Recording is **opt-in** per player. The store build of the mod contains no voice/AI code at all.

## Structure

```
server/          The FastAPI server (main.py, app.py, audio.py, config.py, voices.py, TTS backends)
tools/           Benchmark and tuning scripts (not needed to run the server)
tests/           Unit tests (pytest)
run_server.bat  Start the server
record_sample.bat  Record a sample clip for testing
```

## Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Server status (STT, TTS, Piper ready?) |
| `/stt` | POST | Speech-to-text (faster-whisper) |
| `/chat` | POST | Chat via Ollama |
| `/tts` | POST | Text-to-speech (voice clone or Piper fallback) |
| `/voice/{pid}/clip` | POST | Add a voice clip for a player |
| `/voice/{pid}/build` | POST | Build a voice profile from clips |
| `/voice/{pid}` | GET | Voice profile status |

## Setup

1. **Python 3.11** recommended.

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   venv/Scripts/pip install -r requirements.txt
   ```

3. **Optional — voice cloning:** XTTS-v2 (Coqui TTS) is licensed under the **CPML (non-commercial)**. It is not installed automatically. If you want voice cloning:
   ```bash
   pip install TTS torch
   ```
   Without it, the server falls back to Piper (a simple synthetic voice).

4. **Ollama** must be running locally for the `/chat` endpoint (default: `http://127.0.0.1:11434`).

5. On first start, the server downloads the AI models from Hugging Face (one-time, ~1–2 GB).

## Run

```bash
run_server.bat
```

Or directly:
```bash
venv/Scripts/python -m server.main
```

The server listens on `127.0.0.1:8765` by default. Configuration is in `server_config.json` (created automatically on first start, not committed to the repo).

## Tests

```bash
pip install -r requirements-test.txt
pytest tests/ -v
```

The tests cover the loopback security enforcement, audio processing, voice profile management, and the API endpoints. They do **not** require the AI models to be downloaded.

## Privacy

See the [PRIVACY.md](https://github.com/Toastbrot1098/MaskedMimic/blob/main/PRIVACY.md) in the main MaskedMimic repository for the full privacy policy. In short:

- Voice clips go player → host only, over the game's own connection.
- The AI server is loopback-only, enforced in code.
- No telemetry, no third-party uploads.
- Recording is opt-in per player.