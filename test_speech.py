import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel
from scipy.signal import resample_poly

print("Loading Whisper...")

model = WhisperModel(
    "base",
    device="cpu",
    compute_type="int8",
)

print("Whisper loaded!")
print("\nSpeak clearly for 5 seconds...")

# Record using the microphone's native sample rate
recording = sd.rec(
    int(5 * 48000),
    samplerate=48000,
    channels=1,
    dtype="float32",
    device=12,
)

sd.wait()

print("Recording finished!")

audio = recording.flatten()

print("Audio level:", np.max(np.abs(audio)))
print("Average level:", np.mean(np.abs(audio)))

# Convert 48 kHz -> 16 kHz for Whisper
audio_16k = resample_poly(audio, 1, 3).astype(np.float32)

print("Transcribing...")

segments, info = model.transcribe(
    audio_16k,
    beam_size=5,
    language="en",
)

text = " ".join(segment.text for segment in segments).strip()

print("\nYou said:")
print(text)