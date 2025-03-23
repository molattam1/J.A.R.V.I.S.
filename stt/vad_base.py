import pyaudio
import numpy as np
import torch

# Load Silero VAD model
vad_model, utils = torch.hub.load('snakers4/silero-vad', 'silero_vad')
get_speech_timestamps = utils[0]

# PyAudio parameters
RATE, CHUNK = 16000, 512

# Initialize PyAudio
stream = pyaudio.PyAudio().open(format=pyaudio.paInt16, channels=1, rate=RATE, input=True, frames_per_buffer=CHUNK)

print("Listening for speech...")
try:
    while True:
        audio_data = np.frombuffer(stream.read(CHUNK, exception_on_overflow=False), dtype=np.int16).astype(np.float32) / 32768.0
        if len(audio_data) == CHUNK and vad_model(torch.tensor(audio_data).unsqueeze(0), RATE).item() > 0.6:
            print("Speech detected")
except KeyboardInterrupt:
    print("\nStopping...")
finally:
    stream.stop_stream(), stream.close(), pyaudio.PyAudio().terminate()
