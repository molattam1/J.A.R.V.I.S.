import collections
import time
import wave

import numpy as np
import torch


def record_via_vad(audio, vad_model, asr_model, transcription_callback, rate=16000, chunk_size=512, silence_threshold=2):
    print("Recording...")
    stream = audio.open(format=8, channels=1, rate=rate, input=True, frames_per_buffer=chunk_size)
    pre_buffer = collections.deque(maxlen=int(rate / chunk_size))
    frames, last_speech_time = [], None
    recording_active = False

    while True:
        data = stream.read(chunk_size, exception_on_overflow=False)
        audio_float = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        confidence = vad_model(torch.tensor(audio_float).unsqueeze(0), rate).item()

        if confidence > 0.5:
            last_speech_time = time.time()
            if not recording_active:
                print("Speech detected! Starting recording...")
                frames.extend(pre_buffer)
            recording_active = True

        if recording_active:
            frames.append(data)

        if recording_active and last_speech_time and (time.time() - last_speech_time > silence_threshold):
            print("Silence detected, stopping recording.")
            filename = "temp.wav"
            with wave.open(filename, 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(audio.get_sample_size(8))
                wf.setframerate(rate)
                wf.writeframes(b''.join(frames))

            transcription_callback(filename)
            frames, recording_active, last_speech_time = [], False, None
            print("Listening for speech...")

        pre_buffer.append(data)
