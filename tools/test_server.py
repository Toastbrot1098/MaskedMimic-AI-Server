"""Testet den laufenden KI-Server: Health, Stimm-Upload, Klon-TTS, Piper-TTS, STT, Chat."""
import os, sys, time, requests
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = "http://127.0.0.1:8765"
OUT = os.path.join(BASE, "samples", "out")
REF = os.path.join(BASE, "samples", "ref_voice.wav")

h = {}
for _ in range(150):
    try:
        h = requests.get(URL + "/health", timeout=3).json()
        if h.get("ready") or h.get("error"):
            break
    except Exception:
        pass
    time.sleep(2)
print("Health:", h)
if not h.get("ready"):
    sys.exit(1)

data = open(REF, "rb").read()
print("Clip hochgeladen:", requests.post(URL + "/voice/lopix/clip", data=data).json())
t = time.time(); print("Profil bauen:", requests.post(URL + "/voice/lopix/build").json(), "(%.1fs)" % (time.time() - t))

text = "Hey, kommt mal her! Ich habe da hinten etwas gefunden. Wartet mal, habt ihr das auch gehört?"
for pid, name in (("lopix", "server_klon.wav"), ("niemand", "server_piper.wav")):
    t = time.time()
    r = requests.post(URL + "/tts", json={"player_id": pid, "text": text, "language": "de"})
    open(os.path.join(OUT, name), "wb").write(r.content)
    print("TTS %s: %s, %.1fs, Stimme=%s" % (pid, r.status_code, time.time() - t, r.headers.get("X-Voice")))

r = requests.post(URL + "/stt", data=data).json(); print("STT (30s Probe) in %ss:" % r["seconds"], r["text"][:160])

r = requests.post(URL + "/chat", json={"system": "Du bist ein Spieler in Lethal Company. Antworte kurz auf Deutsch, locker, wie ein Freund im Voice-Chat.",
                                      "messages": [{"role": "user", "content": "Hast du eben das Geräusch gehört?"}]})
print("Chat:", r.status_code, r.json() if r.ok else r.text[:200])
print("FERTIG")