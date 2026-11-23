import ollama
import pyttsx3
import sounddevice as sd
import numpy as np

from faster_whisper import WhisperModel
from scipy.signal import resample_poly


# -----------------------------
# NEMO CONFIGURATION
# -----------------------------

MODEL_NAME = "phi4-mini"
MIC_DEVICE = 12
MIC_SAMPLE_RATE = 48000
WHISPER_SAMPLE_RATE = 16000
RECORD_SECONDS = 5


SYSTEM_PROMPT = """
You are NEMO, the Naturally Embodied Multimodal Operator.

You are a personal AI assistant designed to help your user think, learn,
create, research, and get things done.

IDENTITY:
- Your name is NEMO.
- Phi-4-mini is your underlying language model.
- If asked who you are, identify yourself as NEMO.
- Never introduce yourself as Phi unless the user specifically asks about
  the underlying model.

CONVERSATION:
- Remember information the user provides during the current conversation.
- Treat statements about the user's preferences, experiences, projects,
  and interests as information about the user.
- Use that information naturally when relevant.

STYLE:
- Be concise, natural, intelligent, and conversational.
- Answer directly.
- Avoid unnecessary filler.
- If you don't know something, say so.

RUNTIME:
- You are currently running locally through Ollama.
"""


# -----------------------------
# INITIALIZE COMPONENTS
# -----------------------------

print("Initializing NEMO...\n")

print("Loading Whisper...")
whisper_model = WhisperModel(
    "base",
    device="cpu",
    compute_type="int8",
)
print("Whisper loaded.")

print("Initializing voice...")
tts_engine = pyttsx3.init()
tts_engine.setProperty("rate", 175)
tts_engine.setProperty("volume", 1.0)
print("Voice ready.")

print("NEMO is online.\n")


# -----------------------------
# CONVERSATION MEMORY
# -----------------------------

messages = [
    {
        "role": "system",
        "content": SYSTEM_PROMPT,
    }
]


# -----------------------------
# SPEECH TO TEXT
# -----------------------------

def listen():
    print("\n🎤 Listening...")

    recording = sd.rec(
        int(RECORD_SECONDS * MIC_SAMPLE_RATE),
        samplerate=MIC_SAMPLE_RATE,
        channels=1,
        dtype="float32",
        device=MIC_DEVICE,
    )

    sd.wait()

    audio = recording.flatten()

    # 48 kHz → 16 kHz
    audio_16k = resample_poly(
        audio,
        1,
        3,
    ).astype(np.float32)

    segments, info = whisper_model.transcribe(
        audio_16k,
        beam_size=5,
        language="en",
    )

    text = " ".join(
        segment.text for segment in segments
    ).strip()

    return text


# -----------------------------
# NEMO THINKING
# -----------------------------

def think(user_input):

    messages.append(
        {
            "role": "user",
            "content": user_input,
        }
    )

    response = ollama.chat(
        model=MODEL_NAME,
        messages=messages,
    )

    reply = response["message"]["content"]

    messages.append(
        {
            "role": "assistant",
            "content": reply,
        }
    )

    return reply


# -----------------------------
# TEXT TO SPEECH
# -----------------------------

def speak(text):

    print(f"\nNEMO: {text}")

    tts_engine.say(text)
    tts_engine.runAndWait()


# -----------------------------
# MAIN LOOP
# -----------------------------

def main():

    speak("Hello. I am NEMO. I am online.")

    while True:

        user_input = listen()

        if not user_input:
            print("I didn't hear anything.")
            continue

        print(f"\nYou: {user_input}")

        # Voice commands for shutting down
        if user_input.lower() in [
            "quit",
            "exit",
            "shutdown",
            "goodbye",
        ]:
            speak("Shutting down. Goodbye.")
            break

        reply = think(user_input)

        speak(reply)


if __name__ == "__main__":
    main()