import os
import collections
import string
import wave
import time
import pyaudio
import torch
import numpy as np
from openwakeword.model import Model
import nemo.collections.asr as nemo_asr
from pydub import AudioSegment
from pydub.playback import play
import threading


# --- Load Models ---
owwModel = Model(wakeword_models=["hey jarvis"], inference_framework="onnx")
vad_model, utils = torch.hub.load('snakers4/silero-vad', 'silero_vad')
asr_model = nemo_asr.models.ASRModel.from_pretrained("nvidia/canary-1b-flash")


# --- Audio Settings ---
RATE, CHANNELS, FORMAT = 16000, 1, pyaudio.paInt16
WAKE_CHUNK_SIZE, VAD_CHUNK = 3000, 512
CONFIDENCE_THRESHOLD, COOLDOWN_TIME, SILENCE_THRESHOLD = 0.5, 2, 2


# --- Initialize PyAudio ---
audio = pyaudio.PyAudio()
mic_stream_wake = audio.open(format=FORMAT, channels=CHANNELS, rate=16000, input=True, frames_per_buffer=WAKE_CHUNK_SIZE)


def play_sound():
    sound = AudioSegment.from_file("/home/finch/J.A.R.V.I.S./assets/sounds/startup.wav")  # Replace with your sound
    play(sound)


def clean_text(text):
    text = text.lower()  # Convert to lowercase
    text = text.translate(str.maketrans('', '', string.punctuation))  # Remove punctuation
    text = text.strip()  # Remove leading/trailing spaces
    return text


def record_via_vad():
    print("Recording...")
    stream = audio.open(format=FORMAT, channels=CHANNELS, rate=RATE, input=True, frames_per_buffer=VAD_CHUNK)

    pre_buffer = collections.deque(maxlen=int(RATE / VAD_CHUNK))  # Store ~1 sec of past audio
    frames, last_speech_time = [], None
    recording_active = False

    while True:
        data = stream.read(VAD_CHUNK, exception_on_overflow=False)
        audio_float = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        confidence = vad_model(torch.tensor(audio_float).unsqueeze(0), RATE).item()

        if confidence > 0.6:
            last_speech_time = time.time()
            if not recording_active:
                print("Speech detected! Starting recording...")
                frames.extend(pre_buffer)  # Append pre-buffered audio
            recording_active = True

        if recording_active:
            frames.append(data)

        # Stop recording if silence persists
        if recording_active and last_speech_time and (time.time() - last_speech_time > SILENCE_THRESHOLD):
            print("Silence detected, stopping recording.")
            filename = "temp.wav"
            with wave.open(filename, 'wb') as wf:
                wf.setnchannels(CHANNELS)
                wf.setsampwidth(audio.get_sample_size(FORMAT))
                wf.setframerate(RATE)
                wf.writeframes(b''.join(frames))

            print("Transcribing...")
            print("Transcription:", asr_model.transcribe([filename], pnc='yes')[0].text)
            os.remove(filename)

            # Reset buffers and restart speech detection
            frames, recording_active, last_speech_time = [], False, None
            print("Listening for speech...")

        pre_buffer.append(data)  # Always keep the last second of audio in memory


def listen_for_wake_word():
    print("Listening for wake word...")

    # Discard initial audio buffers to prevent false wake word activations
    for _ in range(5):
        mic_stream_wake.read(WAKE_CHUNK_SIZE, exception_on_overflow=False)

    # Discard first few wake word predictions to filter out false activations
    for _ in range(3):
        audio_data = np.frombuffer(mic_stream_wake.read(WAKE_CHUNK_SIZE, exception_on_overflow=False), dtype=np.int16)
        prediction = owwModel.predict(audio_data)
        print(f"Discarded Initial Wake Word Prediction: {prediction}")  # Debugging
        time.sleep(0.1)  # Let the model stabilize

    # Now, start real wake word detection
    while True:
        audio_data = np.frombuffer(mic_stream_wake.read(WAKE_CHUNK_SIZE, exception_on_overflow=False), dtype=np.int16)
        prediction = owwModel.predict(audio_data)
        print(f"Wake Word Prediction: {prediction}")  # Debugging

        if max(prediction.values()) >= CONFIDENCE_THRESHOLD:
            print("Wake word detected! Initiating continuous VAD...")
            threading.Thread(target=play_sound, daemon=True).start()
            break  # Exit wake word loop and start VAD

    # Move to VAD processing
    record_via_vad()


try:
    listen_for_wake_word()
except KeyboardInterrupt:
    print("\nStopping...")
finally:
    mic_stream_wake.stop_stream(), mic_stream_wake.close(), audio.terminate()