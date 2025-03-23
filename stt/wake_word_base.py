import pyaudio
import numpy as np
from openwakeword.model import Model
import time

# Settings
CHUNK_SIZE, MODEL_PATH, CONFIDENCE_THRESHOLD, COOLDOWN_TIME = 2560, "hey jarvis", 0.6, 3

# Initialize PyAudio and Model
audio = pyaudio.PyAudio()
mic_stream = audio.open(format=pyaudio.paInt16, channels=1, rate=16000, input=True, frames_per_buffer=CHUNK_SIZE)
owwModel = Model(wakeword_models=[MODEL_PATH], inference_framework="onnx")

print("Listening for wake word...")
try:
    last_detection_time = 0
    while True:
        if (score := max(owwModel.predict(np.frombuffer(mic_stream.read(CHUNK_SIZE), dtype=np.int16)).values())) >= CONFIDENCE_THRESHOLD:
            if time.time() - last_detection_time >= COOLDOWN_TIME:
                print(f"Wake word Detected! Confidence: ", score)
                print(f"Initiating Jarvis...")
                last_detection_time = time.time()
except KeyboardInterrupt:
    print("\nStopping...")
finally:
    mic_stream.stop_stream()
    mic_stream.close()
    audio.terminate()
