import pyaudio
import numpy as np
import torch
import os
import wave
import time
from openwakeword.model import Model
import torchaudio
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

# --- Wake Word Settings ---
WAKE_CHUNK_SIZE = 2560        # Buffer size for wake word detection
MODEL_PATH = "hey jarvis"       # Path/identifier for wake word model
CONFIDENCE_THRESHOLD = 0.6      # Wake word detection threshold
COOLDOWN_TIME = 3               # Seconds between wake word activations

# --- VAD & Recording Settings ---
RATE = 16000
VAD_CHUNK = 512               # Must be exactly 512 samples for Silero VAD
FORMAT = pyaudio.paInt16
CHANNELS = 1
SILENCE_THRESHOLD = 2         # Seconds of silence to stop recording

# --- Initialize PyAudio ---
audio = pyaudio.PyAudio()

# --- Initialize Wake Word Detection Stream ---
mic_stream_wake = audio.open(
    format=FORMAT,
    channels=CHANNELS,
    rate=RATE,
    input=True,
    frames_per_buffer=WAKE_CHUNK_SIZE
)
owwModel = Model(wakeword_models=[MODEL_PATH], inference_framework="onnx")

# --- Load Silero VAD Model ---
torch.hub.set_dir("./models")
vad_model, utils = torch.hub.load(repo_or_dir='snakers4/silero-vad', model='silero_vad', force_reload=False)
(get_speech_timestamps, _, read_audio, _, _) = utils

device = "cuda"
torch_dtype = torch.float16

model_id = "medium.en"

# Load model and processor
asr_model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, torch_dtype=torch_dtype, low_cpu_mem_usage=False, use_safetensors=True).to(device)

processor = AutoProcessor.from_pretrained(model_id)

# Create ASR pipeline
pipe = pipeline(
    "automatic-speech-recognition",
    model=asr_model,
    tokenizer=processor.tokenizer,
    feature_extractor=processor.feature_extractor,
    torch_dtype=torch_dtype,
    device=device,
)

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

def record_via_vad():
    """
    Open a new stream to record audio using Silero VAD.
    Recording starts when speech is detected and stops after 2 seconds of silence.
    The audio is then saved to a WAV file.
    """
    print("Switching to recording mode via VAD...")
    # Open stream with smaller chunks for VAD
    stream = audio.open(
        format=FORMAT,
        channels=CHANNELS,
        rate=RATE,
        input=True,
        frames_per_buffer=VAD_CHUNK
    )
    audio_frames = []
    recording = False
    last_speech_time = time.time()

    while True:
        try:
            data = stream.read(VAD_CHUNK, exception_on_overflow=False)
        except Exception:
            continue
        # Convert audio data to numpy array and normalize
        audio_chunk = np.frombuffer(data, dtype=np.int16)
        audio_float = int2float(audio_chunk)
        if len(audio_float) != VAD_CHUNK:
            continue
        
        # Convert to tensor and evaluate VAD confidence
        audio_tensor = torch.tensor(audio_float).unsqueeze(0)
        confidence = validate_vad(vad_model, audio_tensor).item()

        if confidence > 0.6:
            if not recording:
                print("Speech detected, starting recording...")
                recording = True
            last_speech_time = time.time()
            audio_frames.append(data)
        else:
            if recording and (time.time() - last_speech_time > SILENCE_THRESHOLD):
                print("2 seconds of silence detected, stopping recording.")
                break
            # Optionally, if you want to capture very quiet parts, you can append data here too
            if recording:
                audio_frames.append(data)

    # Clean up VAD stream
    stream.stop_stream()
    stream.close()

    # Save the recorded audio to a WAV file
    filename = "temp.wav"
    wf = wave.open(filename, 'wb')
    wf.setnchannels(CHANNELS)
    wf.setsampwidth(audio.get_sample_size(FORMAT))
    wf.setframerate(RATE)
    wf.writeframes(b''.join(audio_frames))
    wf.close()
    print(f"Recording saved as {filename}")

    if os.path.exists("temp.wav"):
        print("Transcribing...")
        # Load waveform and sample rate
        waveform, sample_rate = torchaudio.load("temp.wav")
        # Convert stereo to mono if needed; if already single-channel, squeeze out the first dimension
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0)
        else:
            waveform = waveform.squeeze(0)
        # Resample to 16kHz if necessary
        waveform = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)(waveform)
        # Squeeze any remaining singleton dimensions to get a 1D tensor
        waveform = waveform.squeeze()
        # Convert waveform to a numpy array
        waveform_numpy = waveform.numpy()

        # Perform transcription with the Whisper pipeline
        result = pipe(waveform_numpy)
        print(result["text"])


        os.remove(filename)

# --- Main Wake Word Detection Loop ---
print("Listening for wake word...")

last_detection_time = 0

try:
    while True:
        data = mic_stream_wake.read(WAKE_CHUNK_SIZE, exception_on_overflow=False)
        audio_data = np.frombuffer(data, dtype=np.int16)
        prediction = owwModel.predict(audio_data)
        for model_name, score in prediction.items():
            if score >= CONFIDENCE_THRESHOLD:
                current_time = time.time()
                # Enforce a cooldown between wake word activations
                if current_time - last_detection_time >= COOLDOWN_TIME:
                    print(f"Wake word Detected! ({model_name}: {score:.2f})")
                    print("Initiating Jarvis...")
                    last_detection_time = current_time
                    # Call the recording function that uses VAD
                    record_via_vad()
except KeyboardInterrupt:
    print("\nStopping...")
finally:
    mic_stream_wake.stop_stream()
    mic_stream_wake.close()
    audio.terminate()