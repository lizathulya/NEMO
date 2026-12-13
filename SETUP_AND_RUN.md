# NEMO V0 — Setup and Run Guide

## 1. Overview

NEMO (Naturally Embodied Multimodal Operator) is a local voice-enabled personal AI assistant developed as an individual CINF 505 design project.

The V0 implementation combines a PySide6 desktop interface, faster-whisper speech recognition, Phi-4-mini through Ollama, deterministic tools, local JSON persistence, and Windows text-to-speech.

---

## 2. Required Environment

The documented NEMO V0 environment requires:

- Windows
- Python 3.13
- Ollama
- Git
- A working microphone
- Internet access for initial model downloads and Google Maps searches

---

## 3. Installation

### Step 1: Clone the Repository

Open PowerShell or a terminal and run:

```powershell
git clone https://github.com/lizathulya/NEMO.git
cd NEMO
```

### Step 2: Create a Virtual Environment

Create a Python virtual environment:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell prevents the activation script from running, you can activate the environment using Command Prompt instead:

```cmd
.venv\Scripts\activate.bat
```

### Step 3: Install Dependencies

Install the Python dependencies listed in `requirements.txt`:

```powershell
pip install -r requirements.txt
```

The main dependencies include:

- `ollama`
- `sounddevice`
- `numpy`
- `faster-whisper`
- `scipy`
- `PySide6`

---

## 4. Ollama Setup

NEMO uses a local Phi-4-mini language model through Ollama.

Install Ollama and download the required model:

```powershell
ollama pull phi4-mini
```

Verify that the model is available:

```powershell
ollama list
```

The model should appear as:

```text
phi4-mini
```

NEMO expects this model to be available locally before the application is run.

---

## 5. Run the Application

From the NEMO project root directory, run:

```powershell
python interface/app.py
```

The NEMO PySide6 desktop interface should open.

Make sure your microphone is connected and available to Windows if you want to use voice input.

---

## 6. First Voice Interaction

NEMO uses `faster-whisper` for speech-to-text.

The application uses the Whisper `base` model. If the model has not already been downloaded and cached, the first voice interaction may require an internet connection to download the model.

After the model has been cached locally, subsequent runs should not need to download it again.

---

## 7. Using NEMO

NEMO supports both conversational interaction and application actions.

Example commands include:

```text
Who are you?
```

```text
Set a reminder to go to the grocery store at 5 PM.
```

```text
Show all reminders.
```

```text
Where can I find chocolate ice cream?
```

```text
Find a grocery store near Albany.
```

These examples demonstrate conversational interaction, reminder creation, persistent information, and Maps search.

---

## 8. Runtime Data

NEMO stores local runtime information in:

```text
interface/data/
```

The application may use files such as:

```text
conversations.json
memory.json
notes.json
reminders.json
```

These files contain runtime information such as conversations, memories, notes, and reminders.

They are intentionally excluded from the public GitHub repository through `.gitignore` so that personal runtime data is not uploaded.

---

## 9. Architecture

The main NEMO processing flow is:

```text
Microphone / Text
      ↓
PySide6 Interface
      ↓
Speech Recognition
      ↓
Request / Intent Routing
      ↓
 ┌───────────────┬─────────────────┐
 ↓               ↓                 ↓
Local Tools      Persistent Data   Ollama
 ↓               ↓                 ↓
Reminders        JSON Storage      Phi-4-mini
Maps             Memory            Response
 ↓               ↓                 ↓
 └───────────────┴─────────────────┘
                  ↓
             NEMO Response
                  ↓
              Windows TTS
```

NEMO uses a hybrid approach.

The local language model is used for conversational responses and general reasoning. Deterministic application logic is used for actions that require reliable state changes, such as reminders, persistent storage, and Maps searches.

This design prevents the language model from simply claiming that an action occurred without the application actually performing and storing that action.

---

## 10. Troubleshooting

### Problem: Ollama model is not found

Check the installed models:

```powershell
ollama list
```

If `phi4-mini` is not listed, download it:

```powershell
ollama pull phi4-mini
```

Then try running NEMO again.

---

### Problem: Microphone or voice input does not work

Check that:

- The microphone is connected.
- Windows recognizes the microphone.
- Microphone permissions are enabled.
- The desired microphone is available as an audio input device.

The repository includes several test scripts that can be used to troubleshoot the audio and speech components:

```text
test_audio_devices.py
test_microphone.py
test_speech.py
test_tts.py
test_tts_loop.py
test_whisper.py
test_windows_tts.py
```

---

### Problem: The first voice interaction is slow

The first speech-recognition run may take longer because the Whisper model may need to be downloaded or loaded.

Once the model is cached locally, later interactions should be faster.

---

### Problem: Text-to-speech does not work

NEMO V0 uses Windows PowerShell speech synthesis for text-to-speech.

Because of this, the documented V0 implementation is Windows-oriented.

Check that Windows speech functionality is available and that the application is being run on a supported Windows environment.

---

### Problem: Google Maps search does not work

Google Maps searches require an internet connection.

Make sure the computer is connected to the internet before using store or location-search commands.

---

## 11. Project Structure

The main project structure is:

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

---

## 12. Technical Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.13 |
| Desktop Interface | PySide6 |
| Local LLM Runtime | Ollama |
| Language Model | Phi-4-mini |
| Speech-to-Text | faster-whisper |
| Audio Input | sounddevice |
| Numerical Processing | NumPy |
| Audio Resampling | SciPy |
| Text-to-Speech | Windows PowerShell Speech Synthesis |
| Maps Search | Google Maps URL search |
| Runtime Storage | Local JSON files |
| Version Control | Git / GitHub |

---

## 13. Known Limitations

NEMO V0 is a class-project prototype and has several limitations.

### Speech Recognition

Speech recognition can occasionally misunderstand short commands, names, or unclear audio.

### Platform

The documented setup is Windows-oriented because the final text-to-speech implementation uses Windows PowerShell speech synthesis.

### Local Model

NEMO requires Ollama and the Phi-4-mini model to be installed locally.

### Internet

Internet access may be required for:

- Initial Whisper model download
- Google Maps searches

### Scope

NEMO V0 is intentionally a working first version. It does not yet implement the larger vision of a fully embodied multimodal assistant.

---

## 14. Current Version

This documentation describes **NEMO V0**, the version submitted for the CINF 505 design project.

The core assistant loop is:

**Listen → Understand → Act/Respond → Remember → Speak**

Future versions could expand NEMO with capabilities such as:

- Embodiment
- Vision and multimodal input
- Richer tool interaction
- Stronger long-term memory
- Permissions and safety controls
- More robust speech interaction
- Physical-system interaction

---

## 15. Final Run Command

After completing the installation steps, the main command for launching NEMO is:

```powershell
python interface/app.py
```

---

## 16. Repository

GitHub repository:

https://github.com/lizathulya/NEMO

---

## 17. Project Information

**Project:** NEMO — Naturally Embodied Multimodal Operator  
**Course:** CINF 505 — Advanced Concepts and Practices in Software Development  
**Project Type:** Individual Design Project  
**Version:** NEMO V0  
**Developer:** Athulya Liz Mathew
