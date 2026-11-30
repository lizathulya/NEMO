import pyttsx3
import time

print("Starting TTS loop test...")

for i, message in enumerate([
    "This is NEMO speaking for the first time.",
    "This is NEMO speaking for the second time.",
    "This is NEMO speaking for the third time.",
], start=1):

    print(f"\nTest {i}:")
    print(message)

    engine = pyttsx3.init()

    engine.setProperty("rate", 175)
    engine.setProperty("volume", 1.0)

    engine.say(message)
    engine.runAndWait()
    engine.stop()

    print("Speech finished.")

    time.sleep(1)

print("\nTTS loop test complete.")