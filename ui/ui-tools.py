import pyaudio
import wave
import os


class Media:
    def __init__(self, file_name):
        self.file_name = file_name

    def play_audio(self):
        base_path = r"/home/finch/jarvis/ui/sounds"
        file_type = ".wav"
        full_path = os.path.join(base_path, self.file_name) + file_type

        if not os.path.exists(full_path):
            print(f"Error: File '{full_path}' not found.")
            return
        
        try:
            f = wave.open(full_path, "rb")
            p = pyaudio.PyAudio()

            stream = p.open(
                format=p.get_format_from_width(f.getsampwidth()),  
                channels=f.getnchannels(),  
                rate=f.getframerate(),  
                output=True
            )
            
            data = f.readframes(1024)
            
            while data:
                stream.write(data)
                data = f.readframes(1024)

            # Cleanup
            stream.stop_stream()
            stream.close()
            p.terminate()
            f.close()

        except Exception as e:
            print(f"Error playing audio: {e}")

    def play_video(self):
        pass

def main():
    Media("stomp-1").play_audio()

if __name__ == "__main__":
    main()