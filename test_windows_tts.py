import subprocess

messages = [
    "This is NEMO speaking for the first time.",
    "This is NEMO speaking for the second time.",
    "This is NEMO speaking for the third time.",
]

for message in messages:
    print(f"\nSpeaking: {message}")

    powershell_command = (
        "Add-Type -AssemblyName System.Speech; "
        "$speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$speaker.Speak('{message}'); "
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

print("\nWindows TTS test complete.")