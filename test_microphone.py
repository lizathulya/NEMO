import sounddevice as sd
import numpy as np

MIC_SAMPLE_RATE = 48000
RECORD_SECONDS = 5

print("Testing NEMO default microphone...")
print("Speak normally for 5 seconds...\n")

recording = sd.rec(
    int(RECORD_SECONDS * MIC_SAMPLE_RATE),
    samplerate=MIC_SAMPLE_RATE,
    channels=1,
    dtype="float32",
)

sd.wait()

audio = recording.flatten()

print("Recording finished.\n")

print("--- AUDIO DIAGNOSTICS ---")
print("dtype:", audio.dtype)
print("shape:", audio.shape)
print("max:", np.max(audio))
print("min:", np.min(audio))
print("abs max:", np.max(np.abs(audio)))
print("mean:", np.mean(audio))
print("abs mean:", np.mean(np.abs(audio)))
print("finite:", np.all(np.isfinite(audio)))
print("NaN count:", np.isnan(audio).sum())
print("Inf count:", np.isinf(audio).sum())
print("-------------------------")

if (
    np.all(np.isfinite(audio))
    and np.max(np.abs(audio)) <= 1.0
    and np.max(np.abs(audio)) > 0.001
):
    print("\n✅ REAL MICROPHONE SIGNAL DETECTED.")
else:
    print("\n❌ Signal does not look usable.")