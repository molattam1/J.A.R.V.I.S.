import pyaudio
import numpy as np
from openwakeword.model import Model
import time

# Settings
CHUNK_SIZE = 2560  # Adjust if needed
MODEL_PATH = "hey jarvis"  # Path to wake word model
CONFIDENCE_THRESHOLD = 0.6  # 60%

audio = pyaudio.PyAudio()
mic_stream = audio.open(format=pyaudio.paInt16, channels=1, rate=16000, input=True, frames_per_buffer=CHUNK_SIZE)
owwModel = Model(wakeword_models=[MODEL_PATH], inference_framework="onnx") # Load OpenWakeWord model

print("Listening for wake word...")

try:
    COOLDOWN_TIME = 3  # Seconds
    last_detection_time = 0  # Track last wake word detection time

    while True:
        audio_data = np.frombuffer(mic_stream.read(CHUNK_SIZE), dtype=np.int16)
        prediction = owwModel.predict(audio_data)

        for model_name, score in prediction.items():
            if score >= CONFIDENCE_THRESHOLD:
                current_time = time.time()

                # Check if cooldown time has passed
                if current_time - last_detection_time >= COOLDOWN_TIME:
                    print(f"Wakeword Detected! ({model_name}: {score:.2f})")
                    print("Initiating Jarvis...")
                    last_detection_time = current_time  # Reset cooldown timer

except KeyboardInterrupt:
    print("\nStopping...")
finally:
    mic_stream.stop_stream()
    mic_stream.close()
    audio.terminate()