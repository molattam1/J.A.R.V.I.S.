import torch
import torchaudio
import numpy as np
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

model_id = "openai/whisper-large-v3-turbo"

# Load model and processor
model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, torch_dtype=torch_dtype, low_cpu_mem_usage=False, use_safetensors=True).to(device)

processor = AutoProcessor.from_pretrained(model_id)

# Create ASR pipeline
pipe = pipeline(
    "automatic-speech-recognition",
    model=model,
    tokenizer=processor.tokenizer,
    feature_extractor=processor.feature_extractor,
    torch_dtype=torch_dtype,
    device=device,
)


# Load and process audio correctly
audio_path = "/home/finch/J.A.R.V.I.S./stt/audio2.wav"
waveform, sample_rate = torchaudio.load(audio_path)  # Load waveform
waveform = waveform.mean(dim=0) if waveform.shape[0] > 1 else waveform  # Convert stereo to mono
waveform = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)(waveform)  # Resample to 16kHz

# Convert waveform to numpy array (expected input format for Whisper)
waveform_numpy = waveform.numpy()

# Perform transcription with Whisper pipeline
result = pipe(waveform_numpy, sampling_rate=16000)
print(result["text"])