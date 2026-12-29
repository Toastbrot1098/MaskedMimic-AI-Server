import sys, time, requests
URL = "http://127.0.0.1:8765"
model = sys.argv[1] if len(sys.argv) > 1 else None
system = ("Du bist Fritz, ein Spieler in Lethal Company, und sprichst mit deinen Freunden im Voice-Chat. "
          "Antworte IMMER auf Deutsch, in hoechstens zwei kurzen, lockeren Saetzen, ohne Erklaerungen.")
prompts = ["Hast du eben das Geraeusch gehoert?", "Wo warst du eigentlich die ganze Zeit?", "Komm, lass uns zusammen die Treppe hochgehen."]
for p in prompts:
    body = {"system": system, "messages": [{"role": "user", "content": p}]}
    if model:
        body["model"] = model
    t = time.time()
    r = requests.post(URL + "/chat", json=body)
    print("[%.1fs] %s -> %s" % (time.time() - t, p, r.json().get("text") if r.ok else r.text[:150]))
print("FERTIG")