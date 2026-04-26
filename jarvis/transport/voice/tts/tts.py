from kokoro import KPipeline
import tempfile
import os
import soundfile as sf

# Initialize the TTS pipeline
pipeline = KPipeline(lang_code='b', repo_id='hexgrad/Kokoro-82M', device='cuda')

# TTS Input Text
text = '''
Good morning, sir. Shall we get to work ?"
'''

# Generate audio chunks
generator = pipeline(text, voice='bf_isabella', speed=1.1, split_pattern=r'\n+') #bf_isabella, bf_emma

# Temporary file playback loop
prev_temp_file = None  # Store the last temp file for deletion

for i, (gs, ps, audio) in enumerate(generator):
    print(f"Playing chunk {i+1}...")
    
    # Create a temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_audio_file:
        sf.write(temp_audio_file.name, audio, 24000)  # Save the chunk in a temp file
        temp_audio_path = temp_audio_file.name

    # Play the new chunk
    os.system(f"aplay {temp_audio_path}")  # Use aplay (Linux) for playback

    # Delete previous temp file to avoid unnecessary storage
    if prev_temp_file and os.path.exists(prev_temp_file):
        os.remove(prev_temp_file)

    # Store the current file path to delete it on the next iteration
    prev_temp_file = temp_audio_path

# Final cleanup: Remove last remaining temp file
if prev_temp_file and os.path.exists(prev_temp_file):
    os.remove(prev_temp_file)

print("Playback complete.")
