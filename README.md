# NEMO --- Naturally Embodied Multimodal Operator

NEMO is a local personal AI assistant built in Python. It combines voice
input, a local language model, persistent memory, reminders, notes,
conversation history, and a desktop GUI into one assistant designed to
feel more like a personal operator than a simple chatbot.

## Features

-   Voice input using `faster-whisper`
-   Local LLM responses using Phi-4-mini through Ollama
-   Persistent conversation history
-   Persistent notes
-   Persistent reminders with natural-language time parsing
-   Persistent user memory
-   Google Maps store/shop search
-   Windows text-to-speech
-   PySide6 desktop interface
-   Background workers for voice recognition and LLM responses
-   Local runtime storage

## How NEMO Works

``` text
Voice / Text Input
        ↓
PySide6 Interface
        ↓
Request Router
   ┌────┼───────────────┐
   ↓    ↓               ↓
Whisper  Local Tools    Ollama
   ↓    ↓               ↓
 Text   Reminders/      Phi-4-mini
        Notes/Memory/       ↓
        Maps/Clock       Response
   └────┬───────────────┘
        ↓
   NEMO Interface
        ↓
 Windows TTS
```

Deterministic tasks such as reminders and store searches are handled by
the application rather than being delegated to the language model.

## Requirements

-   Windows
-   Python 3.13
-   Ollama
-   An Ollama model named `phi4-mini`
-   A working microphone for voice input
-   Internet access for initial model downloads and Google Maps searches

## Installation

### 1. Clone the repository

``` powershell
git clone https://github.com/lizathulya/NEMO.git
cd NEMO
```

### 2. Create a virtual environment

``` powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install Python dependencies

``` powershell
pip install -r requirements.txt
```

### 4. Prepare Ollama

Install Ollama, then make sure the required model is available:

``` powershell
ollama pull phi4-mini
```

Verify it with:

``` powershell
ollama list
```

NEMO expects the model name:

``` text
phi4-mini
```

### 5. Run NEMO

From the project root:

``` powershell
python interface/app.py
```

On the first voice interaction, `faster-whisper` may download its `base`
Whisper model if it is not already cached.

## Example Commands

``` text
Who are you?

Set a reminder to go to the grocery store at 5 PM.

Show all reminders.

Where can I find chocolate ice cream?

Find a grocery store near Albany.
```

## Project Structure

``` text
NEMO/
├── interface/
│   ├── app.py
│   ├── nemo_avatar.png
│   └── data/
│       ├── conversations.json
│       ├── memory.json
│       ├── notes.json
│       └── reminders.json
├── main.py
├── test_audio_devices.py
├── test_microphone.py
├── test_speech.py
├── test_tts.py
├── test_tts_loop.py
├── test_whisper.py
├── test_windows_tts.py
├── requirements.txt
├── .gitignore
└── LICENSE
```

The JSON files inside `interface/data/` are runtime files. They are
intentionally ignored by Git so personal conversations, memories, notes,
and reminders are not uploaded to the public repository.

## Technical Stack

  Component          Technology
  ------------------ -------------------------------------
  Language           Python
  GUI                PySide6
  LLM                Phi-4-mini via Ollama
  Speech-to-text     faster-whisper
  Audio              sounddevice + NumPy
  Audio resampling   SciPy
  Text-to-speech     Windows PowerShell Speech Synthesis
  Maps               Google Maps URL search
  Storage            Local JSON files

## Design Notes

NEMO uses a hybrid approach:

-   **LLM:** handles conversational responses and general reasoning.
-   **Deterministic application logic:** handles reminders, persistent
    storage, Maps searches, and other actions where predictable behavior
    matters.
-   **Local storage:** keeps NEMO's runtime memory and conversation data
    on the user's machine.
-   **Background workers:** voice recognition and LLM requests run
    outside the main GUI thread to keep the interface responsive.

## Current Version

This repository represents **NEMO V0** --- a working local personal
assistant built as a class design project.

V0 focuses on the core assistant loop:

**Listen → Understand → Act/Respond → Remember → Speak**

## License

See the `LICENSE` file for the project's license.
