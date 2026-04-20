import threading
import time

import numpy as np
from pydub import AudioSegment
from pydub.playback import play


def play_sound():
    sound = AudioSegment.from_file("/home/finch/J.A.R.V.I.S./assets/sounds/startup.wav")
    play(sound)

def listen_for_wake_word(mic_stream, model, callback, threshold=0.5, chunk_size=3000):
    print("Listening for wake word...")

    for _ in range(5):
        mic_stream.read(chunk_size, exception_on_overflow=False)

    for _ in range(3):
        audio_data = np.frombuffer(mic_stream.read(chunk_size, exception_on_overflow=False), dtype=np.int16)
        prediction = model.predict(audio_data)
        print(f"Discarded Initial Wake Word Prediction: {prediction}")
        time.sleep(0.1)

    while True:
        audio_data = np.frombuffer(mic_stream.read(chunk_size, exception_on_overflow=False), dtype=np.int16)
        prediction = model.predict(audio_data)
        print(f"Wake Word Prediction: {prediction}")

        if max(prediction.values()) >= threshold:
            print("Wake word detected! Initiating VAD...")
            threading.Thread(target=play_sound, daemon=True).start()
            callback()
            break
