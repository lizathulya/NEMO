# NEMO — Naturally Embodied Multimodal Operator

**NEMO** is a local personal AI assistant built in Python. It combines voice input, a local language model, persistent memory, reminders, notes, conversation history, and a desktop GUI into one assistant designed to feel more like a personal operator than a simple chatbot.

## Features

- Voice input using `faster-whisper`
- Local LLM responses using Phi-4-mini through Ollama
- Persistent conversation history
- Persistent notes
- Persistent reminders with natural-language time parsing
- Persistent user memory
- Google Maps store/shop search
- Windows text-to-speech
- PySide6 desktop interface
- Background workers for voice recognition and LLM requests
- Local runtime storage

## How NEMO Works

```text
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

NEMO uses a hybrid approach. Conversational requests are handled by the local language model, while actions such as reminders and store searches are handled through deterministic application logic where predictable behavior matters.

## Requirements

The documented V0 environment is:

- Windows
- Python 3.13
- Ollama
- An Ollama model named `phi4-mini`
- A working microphone for voice input
- Internet access for initial model downloads and Google Maps searches

## Installation

### 1. Clone the Repository

```powershell
git clone https://github.com/lizathulya/NEMO.git
cd NEMO
```

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install Python Dependencies

```powershell
pip install -r requirements.txt
```

### 4. Prepare Ollama

Install Ollama and download the required model:

```powershell
ollama pull phi4-mini
```

Verify that the model is available:

```powershell
ollama list
```

NEMO expects the model name:

```text
phi4-mini
```

### 5. Run NEMO

From the project root:

```powershell
python interface/app.py
```

On the first voice interaction, `faster-whisper` may download its `base` Whisper model if it is not already cached.

For a more detailed setup guide, see [SETUP_AND_RUN.md](SETUP_AND_RUN.md).

## Example Commands

Try commands such as:

```text
Who are you?

Set a reminder to go to the grocery store at 5 PM.

Show all reminders.

Where can I find chocolate ice cream?

Find a grocery store near Albany.
```

## Project Structure

```text
NEMO/
├── interface/
│   ├── app.py
│   ├── nemo_avatar.png
│   └── data/
├── main.py
├── test_audio_devices.py
├── test_microphone.py
├── test_speech.py
├── test_tts.py
├── test_tts_loop.py
├── test_whisper.py
├── test_windows_tts.py
├── README.md
├── SETUP_AND_RUN.md
├── requirements.txt
├── .gitignore
└── LICENSE
```

The JSON files inside `interface/data/` are runtime files. They are intentionally ignored by Git so personal conversations, memories, notes, and reminders are not uploaded to the public repository.

## Technical Stack

| Component | Technology |
|---|---|
| Language | Python 3.13 |
| GUI | PySide6 |
| LLM | Phi-4-mini via Ollama |
| Speech-to-text | faster-whisper |
| Audio | sounddevice + NumPy |
| Audio resampling | SciPy |
| Text-to-speech | Windows PowerShell Speech Synthesis |
| Maps | Google Maps URL search |
| Storage | Local JSON files |
| Version Control | Git / GitHub |

## Design Notes

NEMO uses a hybrid architecture:

- **LLM:** handles conversational responses and general reasoning.
- **Deterministic application logic:** handles reminders, persistent storage, Maps searches, and other actions where predictable behavior matters.
- **Local storage:** keeps NEMO's runtime memory and conversation data on the user's machine.
- **Background workers:** voice recognition and LLM requests run outside the main GUI thread to keep the interface responsive.

A key design decision was not to delegate every action to the LLM. Tasks that change persistent state require predictable application behavior and explicit confirmation that the action was actually performed.

## Known Limitations

NEMO V0 is a class-project prototype.

- Speech recognition can misunderstand short commands or names.
- Voice interaction depends on microphone quality and the local speech-recognition model.
- Ollama and the local model must be installed and available.
- The documented setup is Windows-oriented because the final text-to-speech implementation uses Windows PowerShell speech synthesis.
- Google Maps searches require internet access.
- V0 is intentionally scoped as a working first version rather than a fully embodied multimodal agent.

## Current Version

This repository represents **NEMO V0**, a working local personal assistant built as an individual CINF 505 design project.

The core assistant loop is:

**Listen → Understand → Act/Respond → Remember → Speak**

Future development could include embodiment, vision and multimodal input, richer tool interaction, stronger long-term memory, permissions and safety controls, and more robust speech interaction.

## Repository

GitHub: https://github.com/lizathulya/NEMO

## License

See the `LICENSE` file.
