import ollama
import sounddevice as sd
import numpy as np
import subprocess

from faster_whisper import WhisperModel
from scipy.signal import resample_poly


# -----------------------------
# NEMO CONFIGURATION
# -----------------------------

MODEL_NAME = "phi4-mini"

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
print("Voice system: Windows Speech Synthesis")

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
    )

    sd.wait()

    audio = recording.flatten()

    # -----------------------------
    # AUDIO VALIDATION
    # -----------------------------

    if not np.all(np.isfinite(audio)):
        print("❌ Invalid audio detected.")
        return ""

    audio_level = np.max(np.abs(audio))

    print(
        "Audio level:",
        audio_level
    )

    print(
        "Average level:",
        np.mean(np.abs(audio))
    )

    # -----------------------------
    # CHECK FOR SILENCE
    # -----------------------------

    if audio_level < 0.001:
        print("No meaningful audio detected.")
        return ""

    # -----------------------------
    # CONVERT 48 kHz → 16 kHz
    # -----------------------------

    audio_16k = resample_poly(
        audio,
        1,
        3,
    ).astype(np.float32)

    # -----------------------------
    # WHISPER
    # -----------------------------

    segments, info = whisper_model.transcribe(
        audio_16k,
        beam_size=5,
        language="en",
    )

    text = " ".join(
        segment.text
        for segment in segments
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
    print("🔊 Speaking...")

    try:

        # Escape single quotes for PowerShell.
        safe_text = text.replace(
            "'",
            "''",
        )

        powershell_command = (
            "Add-Type -AssemblyName System.Speech; "
            "$speaker = New-Object "
            "System.Speech.Synthesis.SpeechSynthesizer; "
            f"$speaker.Speak('{safe_text}'); "
            "$speaker.Dispose()"
        )

        subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                powershell_command,
            ],
            check=True,
        )

        print("🔊 Speech finished.")

    except Exception as e:

        print(
            f"❌ TTS error: {e}"
        )


# -----------------------------
# SHUTDOWN DETECTION
# -----------------------------

def is_shutdown_command(text):

    text = text.lower().strip()

    shutdown_phrases = [
        "quit",
        "exit",
        "shutdown",
        "shut down",
        "goodbye",
        "bye",
        "stop",
        "stop nemo",
        "shutdown nemo",
        "shut down nemo",
    ]

    return any(
        phrase in text
        for phrase in shutdown_phrases
    )


# -----------------------------
# MAIN LOOP
# -----------------------------

def main():

    print("NEMO voice interface ready.")
    print("Say 'stop', 'bye', or 'shutdown' to exit.\n")

    while True:

        user_input = listen()

        if not user_input:

            print(
                "I didn't hear anything."
            )

            continue

        print(
            f"\nYou: {user_input}"
        )

        # -------------------------
        # Shutdown
        # -------------------------

        if is_shutdown_command(user_input):

            speak(
                "Shutting down. Goodbye."
            )

            break

        # -------------------------
        # Think
        # -------------------------

        reply = think(
            user_input
        )

        # -------------------------
        # Speak
        # -------------------------

        speak(
            reply
        )


# -----------------------------
# START NEMO
# -----------------------------

if __name__ == "__main__":
    main()