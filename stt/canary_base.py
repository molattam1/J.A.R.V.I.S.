import nemo.collections.asr as nemo_asr

asr_model = nemo_asr.models.ASRModel.from_pretrained("nvidia/canary-1b-flash")

transcriptions = asr_model.transcribe(["/home/finch/J.A.R.V.I.S./stt/audio_1.wav"], pnc='yes')
print("Transcription:", transcriptions[0].text)