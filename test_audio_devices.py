import sounddevice as sd

print("Checking microphone configurations...\n")

devices = sd.query_devices()

for i, device in enumerate(devices):
    if device["max_input_channels"] > 0:

        print("=" * 60)
        print(f"DEVICE {i}")
        print("Name:", device["name"])
        print("Host API:", sd.query_hostapis(device["hostapi"])["name"])
        print("Max input channels:", device["max_input_channels"])
        print("Default sample rate:", device["default_samplerate"])

        for channels in range(1, device["max_input_channels"] + 1):

            try:
                sd.check_input_settings(
                    device=i,
                    channels=channels,
                    samplerate=48000,
                )

                print(
                    f"  ✅ {channels} channel(s) @ 48000 Hz"
                )

            except Exception as e:

                print(
                    f"  ❌ {channels} channel(s) @ 48000 Hz"
                )
                print(
                    f"     {e}"
                )