import nemo.collections.asr as nemo_asr
import pyaudio
import torch
from openwakeword.model import Model

from transcription_module import transcribe_and_print
from vad_module import record_via_vad
from wakeword_module import listen_for_wake_word

# Load models
oww_model = Model(wakeword_models=["hey jarvis"], inference_framework="onnx")
vad_model, _ = torch.hub.load('snakers4/silero-vad', 'silero_vad')
asr_model = nemo_asr.models.ASRModel.from_pretrained("nvidia/canary-180m-flash")

# Audio settings
RATE, CHANNELS, FORMAT = 16000, 1, pyaudio.paInt16
WAKE_CHUNK_SIZE, VAD_CHUNK = 3000, 512
CONFIDENCE_THRESHOLD, SILENCE_THRESHOLD = 0.5, 2

# Initialize mic
audio = pyaudio.PyAudio()
mic_stream = audio.open(format=FORMAT, channels=CHANNELS, rate=RATE, input=True, frames_per_buffer=WAKE_CHUNK_SIZE)

# listen_for_wake_word() parameters
params = {
    "mic_stream": mic_stream,
    "model": oww_model,
    "callback": lambda: record_via_vad(audio, vad_model, asr_model, lambda f: transcribe_and_print(f, asr_model), RATE, VAD_CHUNK, SILENCE_THRESHOLD),
    "threshold": CONFIDENCE_THRESHOLD,
    "chunk_size": WAKE_CHUNK_SIZE
}

def cleanup():
    mic_stream.stop_stream()
    mic_stream.close()
    audio.terminate()

# Start wake word detection
try:
    listen_for_wake_word(**params)
except KeyboardInterrupt:
    print("\nStopping...")
finally:
    cleanup()
