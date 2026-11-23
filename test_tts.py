import pyttsx3

print("Initializing NEMO voice...")

engine = pyttsx3.init()

engine.setProperty("rate", 175)
engine.setProperty("volume", 1.0)

print("Speaking...")

engine.say("Hello. I am NEMO. My voice system is working.")
engine.runAndWait()

print("Done.")