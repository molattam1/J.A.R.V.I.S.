import pyaudio
import numpy as np
import torch
from silero_vad import get_speech_timestamps 

# Load Silero VAD model and utilities
torch.hub.set_dir("./models")  # Set the directory for torch.hub
vad_model, utils = torch.hub.load(repo_or_dir='snakers4/silero-vad', model='silero_vad', force_reload=False)
(get_speech_timestamps, _, read_audio, _, _) = utils

# PyAudio parameters
RATE = 16000
CHUNK = 512  # ✅ Must be exactly 512 samples

# Initialize PyAudio
audio = pyaudio.PyAudio()
stream = audio.open(format=pyaudio.paInt16, channels=1, rate=RATE, input=True, frames_per_buffer=CHUNK)

# Function to normalize audio input
def int2float(sound):
    """Normalize int16 audio samples to float32."""
    abs_max = np.abs(sound).max()
    sound = sound.astype('float32')
    if abs_max > 0:
        sound *= 1/32768
    return sound.squeeze()

# Function to validate model predictions
def validate_vad(vad_model, inputs: torch.Tensor, sr: int = 16000):
    """Get the VAD model's confidence for the given audio tensor."""
    with torch.no_grad():
        outs = vad_model(inputs, sr)  # ✅ Pass `sr` explicitly
    return outs

print("Listening for speech...")

try:
    while True:
        # Read exactly 512 samples per chunk
        audio_data = stream.read(CHUNK, exception_on_overflow=False)

        # Convert audio chunk to numpy array and normalize
        audio_chunk = np.frombuffer(audio_data, dtype=np.int16)
        audio_float32 = int2float(audio_chunk)

        # Ensure input is exactly 512 samples
        if len(audio_float32) != 512:
            continue  # Skip this iteration if buffer size is incorrect

        # Convert to tensor
        audio_tensor = torch.tensor(audio_float32).unsqueeze(0)  # ✅ Add batch dimension

        # Perform VAD validation
        confidence = validate(model, audio_tensor).item()

        # If confidence is high, detect speech
        if confidence > 0.6:  # Adjust threshold as needed
            print("Speech detected (Confidence:", round(confidence, 2), ")")

except KeyboardInterrupt:
    print("\nStopping...")

finally:
    # Close the stream
    stream.stop_stream()
    stream.close()
    audio.terminate()
