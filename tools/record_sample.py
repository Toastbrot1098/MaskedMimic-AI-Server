"""Nimmt eine Stimmprobe vom Standard-Mikrofon auf (nur lokal, wird nicht hochgeladen)."""
import sys, time
import numpy as np
import sounddevice as sd
import soundfile as sf

SECONDS = 30
RATE = 24000
OUT = sys.argv[1] if len(sys.argv) > 1 else "samples/ref_voice.wav"

TEXT = (
    "Hallo zusammen, ich bin gerade im Lager und suche nach Schrott. "
    "Hier ist es ziemlich dunkel, ich glaube, ich brauche eine Taschenlampe. "
    "Habt ihr schon etwas Wertvolles gefunden? "
    "Ich habe eine Tuer gehoert und bin mir nicht sicher, was dahinter wartet. "
    "Bleibt bitte in meiner Naehe, ich moechte nicht allein losziehen. "
    "Vorsicht, da vorne bewegt sich etwas. Ich habe keine Ahnung, was das ist. "
    "Wenn jemand etwas sieht, sagt es mir sofort. "
    "So, ich gehe jetzt weiter nach links, folgt mir einfach. "
    "Lasst uns zurueck zum Schiff gehen, bevor es zu spaet ist."
)

print("=" * 60)
print("Stimmprobe aufnehmen (%d Sekunden)" % SECONDS)
print("Mikrofon:", sd.query_devices(kind="input")["name"])
print("=" * 60)
print("\nLies bitte in normalem Spieltempo und normaler Lautstaerke vor:\n")
print(TEXT)
print("\nWenn der Text zu Ende ist, sprich einfach frei weiter (z. B. Spielsprache) bis die Zeit um ist.\n")
for i in range(5, 0, -1):
    print("Start in %d ..." % i)
    time.sleep(1)
print(">>> JETZT SPRECHEN <<<")

audio = sd.rec(int(SECONDS * RATE), samplerate=RATE, channels=1, dtype="float32")
for remaining in range(SECONDS, 0, -5):
    time.sleep(5)
    print("noch %d Sekunden ..." % (remaining - 5) if remaining > 5 else "")
sd.wait()

audio = audio[:, 0]
peak = float(np.max(np.abs(audio)))
rms = float(np.sqrt(np.mean(audio ** 2)))
sf.write(OUT, audio, RATE, subtype="PCM_16")
print("\nGespeichert:", OUT)
print("Spitzenpegel: %.2f  Durchschnitt: %.3f" % (peak, rms))
if peak > 0.98:
    print("Achtung: Aufnahme uebersteuert (zu laut). Bitte etwas leiser oder weiter weg vom Mikro.")
elif peak < 0.1:
    print("Achtung: Aufnahme sehr leise. Bitte lauter sprechen oder Mikro-Pegel erhoehen.")
else:
    print("Pegel sieht gut aus.")
input("\nEnter druecken zum Beenden ...")