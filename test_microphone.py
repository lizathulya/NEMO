import sounddevice as sd
import soundfile as sf
import numpy as np

print("Recording for 5 seconds...")
print("SPEAK NOW!")

recording = sd.rec(
    int(5 * 16000),
    samplerate=16000,
    channels=1,
    dtype="float32",
    device=12,
)

sd.wait()

sf.write("mic_test.wav", recording, 16000)

print("Recording saved as mic_test.wav")
print("Peak:", np.max(np.abs(recording)))
print("Average:", np.mean(np.abs(recording)))