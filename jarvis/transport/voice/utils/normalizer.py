from pydub import AudioSegment

audio_path = None

def normalize_audio(audio_path):
    sound = AudioSegment.from_wav(audio_path)
    sound = sound.set_channels(1)
    sound.export(audio_path, format="wav")