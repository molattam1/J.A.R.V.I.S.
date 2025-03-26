import os
import string

def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = text.strip()
    return text

def transcribe_and_print(filename, asr_model):
    print("Transcribing...")
    transcription = asr_model.transcribe([filename], pnc='yes')[0].text
    print("Transcription:", clean_text(transcription))
    os.remove(filename)
