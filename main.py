import ollama
import sounddevice as sd
import numpy as np
import subprocess

from datetime import datetime
from faster_whisper import WhisperModel
from scipy.signal import resample_poly


# ============================================================
# NEMO CONFIGURATION
# ============================================================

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

TOOLS:
- Some questions require real-time information from tools.
- When a tool result is provided, use that result instead of guessing.
- Never claim that you cannot access real-time information when a tool
  has provided the required information.
- Do not invent tool results.

RUNTIME:
- You are currently running locally through Ollama.
"""


# ============================================================
# INITIALIZE COMPONENTS
# ============================================================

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


# ============================================================
# CONVERSATION MEMORY
# ============================================================

messages = [
    {
        "role": "system",
        "content": SYSTEM_PROMPT,
    }
]


# ============================================================
# CLOCK TOOL
# ============================================================

def get_current_datetime():
    """
    Get the computer's current local date and time.
    """

    now = datetime.now()

    return {
        "date": now.strftime("%A, %B %d, %Y"),
        "time": now.strftime("%I:%M %p").lstrip("0"),
    }


# ============================================================
# CLOCK INTENT DETECTION
# ============================================================

def needs_clock_tool(user_input):
    """
    Determine whether the user is asking for the current
    date or time.

    This intentionally uses multiple natural-language patterns
    because Whisper may transcribe the same request differently.
    """

    text = user_input.lower().strip()

    # --------------------------------------------------------
    # Normalize common punctuation
    # --------------------------------------------------------

    text = text.replace("?", "")
    text = text.replace(",", "")
    text = text.replace(".", "")

    # --------------------------------------------------------
    # TIME PATTERNS
    # --------------------------------------------------------

    time_patterns = [
        "what time",
        "what is the time",
        "whats the time",
        "what's the time",
        "current time",
        "time right now",
        "time now",
        "what time now",
        "tell me the time",
        "tell me what time it is",
        "can you tell me the time",
        "do you know the time",
        "do you know what time it is",
        "know what time it is",
    ]

    # --------------------------------------------------------
    # DATE PATTERNS
    # --------------------------------------------------------

    date_patterns = [
        "what date",
        "what is the date",
        "whats the date",
        "what's the date",
        "current date",
        "today's date",
        "todays date",
        "what day is it",
        "what day is today",
        "what is today's date",
        "what is todays date",
        "tell me the date",
        "tell me today's date",
        "tell me todays date",
        "what date is it",
    ]

    # --------------------------------------------------------
    # Check patterns
    # --------------------------------------------------------

    for pattern in time_patterns:

        if pattern in text:
            return True

    for pattern in date_patterns:

        if pattern in text:
            return True

    return False


# ============================================================
# TOOL ROUTER
# ============================================================

def route_tool(user_input):
    """
    Decide whether NEMO should use a tool.

    Returns:
        A tool result string if a tool is needed.
        None if no tool is needed.
    """

    if needs_clock_tool(user_input):

        datetime_result = get_current_datetime()

        return (
            "CLOCK TOOL RESULT:\n"
            f"Current local date: {datetime_result['date']}\n"
            f"Current local time: {datetime_result['time']}"
        )

    return None


# ============================================================
# SPEECH TO TEXT
# ============================================================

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

    # --------------------------------------------------------
    # AUDIO VALIDATION
    # --------------------------------------------------------

    if not np.all(np.isfinite(audio)):

        print("❌ Invalid audio detected.")

        return ""

    audio_level = np.max(
        np.abs(audio)
    )

    average_level = np.mean(
        np.abs(audio)
    )

    print(
        "Audio level:",
        audio_level
    )

    print(
        "Average level:",
        average_level
    )

    # --------------------------------------------------------
    # SILENCE DETECTION
    # --------------------------------------------------------

    if audio_level < 0.001:

        print(
            "No meaningful audio detected."
        )

        return ""

    # --------------------------------------------------------
    # 48 kHz → 16 kHz
    # --------------------------------------------------------

    audio_16k = resample_poly(
        audio,
        1,
        3,
    ).astype(np.float32)

    # --------------------------------------------------------
    # WHISPER
    # --------------------------------------------------------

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


# ============================================================
# NEMO THINKING
# ============================================================

def think(user_input, tool_result=None):

    messages.append(
        {
            "role": "user",
            "content": user_input,
        }
    )

    # --------------------------------------------------------
    # Normal conversation
    # --------------------------------------------------------

    if tool_result is None:

        response = ollama.chat(
            model=MODEL_NAME,
            messages=messages,
        )

    # --------------------------------------------------------
    # Conversation with tool information
    # --------------------------------------------------------

    else:

        tool_message = (
            "A real-time tool was used for this request.\n\n"
            f"{tool_result}\n\n"
            "Use this information to answer the user's question.\n"
            "Do not say that you lack access to real-time information.\n"
            "Do not mention the internal tool system.\n"
            "Answer naturally and concisely."
        )

        tool_messages = messages + [
            {
                "role": "system",
                "content": tool_message,
            }
        ]

        response = ollama.chat(
            model=MODEL_NAME,
            messages=tool_messages,
        )

    reply = response["message"]["content"]

    messages.append(
        {
            "role": "assistant",
            "content": reply,
        }
    )

    return reply


# ============================================================
# TEXT TO SPEECH
# ============================================================

def speak(text):

    print(
        f"\nNEMO: {text}"
    )

    print(
        "🔊 Speaking..."
    )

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

        print(
            "🔊 Speech finished."
        )

    except Exception as e:

        print(
            f"❌ TTS error: {e}"
        )


# ============================================================
# SHUTDOWN DETECTION
# ============================================================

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


# ============================================================
# MAIN LOOP
# ============================================================

def main():

    print(
        "NEMO voice interface ready."
    )

    print(
        "Say 'stop', 'bye', or 'shutdown' to exit.\n"
    )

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

        # ----------------------------------------------------
        # SHUTDOWN
        # ----------------------------------------------------

        if is_shutdown_command(
            user_input
        ):

            speak(
                "Shutting down. Goodbye."
            )

            break

        # ----------------------------------------------------
        # TOOL ROUTING
        # ----------------------------------------------------

        tool_result = route_tool(
            user_input
        )

        if tool_result:

            print(
                "\n🛠️ Tool used: clock"
            )

            reply = think(
                user_input,
                tool_result,
            )

        else:

            print(
                "\n🧠 Tool not required. Using NEMO's language model."
            )

            reply = think(
                user_input
            )

        # ----------------------------------------------------
        # SPEAK
        # ----------------------------------------------------

        speak(
            reply
        )


# ============================================================
# START NEMO
# ============================================================

if __name__ == "__main__":

    main()