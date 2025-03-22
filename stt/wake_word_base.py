import pyaudio
import numpy as np
from openwakeword.model import Model

# Settings
CHUNK_SIZE = 1280  # Adjust if needed
MODEL_PATH = "hey jarvis"  # Path to wake word model
CONFIDENCE_THRESHOLD = 0.6  # 60%

audio = pyaudio.PyAudio()
mic_stream = audio.open(format=pyaudio.paInt16, channels=1, rate=16000, input=True, frames_per_buffer=CHUNK_SIZE)
owwModel = Model(wakeword_models=[MODEL_PATH], inference_framework="onnx") # Load OpenWakeWord model

print("Listening for wake word...")

try:
    while True:
        
        audio_data = np.frombuffer(mic_stream.read(CHUNK_SIZE), dtype=np.int16) # Capture audio
        prediction = owwModel.predict(audio_data) # Get wake word prediction

        # Check confidence and print only if detected
        for model_name, score in prediction.items():
            if score >= CONFIDENCE_THRESHOLD:
                print(f"Wakeword Detected! ({model_name}: {score:.2f})")
                print("Initiating Jarvis...")  

except KeyboardInterrupt:
    print("\nStopping...")
finally:
    mic_stream.stop_stream()
    mic_stream.close()
    audio.terminate()