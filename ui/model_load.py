import ollama
import subprocess
import time
import atexit
from PyQt6.QtCore import QThread, pyqtSignal

ollama_process = None  # Global variable for the Ollama process

# --- Start Ollama Server ---
def start_ollama_server():
    """Starts Ollama in the background if not already running."""
    global ollama_process
    if ollama_process is not None:
        print("Ollama is already running.")
        return

    try:
        ollama_process = subprocess.Popen(['ollama', 'serve'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print("Starting Ollama Server...")

        time.sleep(2)  # Wait for Ollama to initialize
        status = subprocess.run(['pgrep', '-f', 'ollama'], capture_output=True, text=True)  # Check if running

        if status.returncode == 0:
            print("Ollama Server is running successfully!")
        else:
            print("Ollama Server might not have started correctly. Check logs.")

    except Exception as e:
        print(f"Error starting Ollama Server: {e}")

# --- Stop Ollama Server ---
def stop_ollama_server():
    """Gracefully stops the Ollama server process."""
    global ollama_process
    if ollama_process:
        print("Stopping Ollama Server...")
        ollama_process.terminate()  # Send SIGTERM
        ollama_process.wait()  # Wait for it to exit
        ollama_process = None
        print("Ollama Server Stopped.")

# Ensure Ollama is stopped when the script exits
atexit.register(stop_ollama_server)

# --- Thread for Streaming AI Response ---
class OllamaResponseThread(QThread):
    response_ready = pyqtSignal(str)

    def __init__(self, message, model):
        super().__init__()
        self.message = message
        self.model = model

    def run(self):
        try:
            stream = ollama.chat(
                model=self.model,
                messages=[{'role': 'user', 'content': self.message}],
                stream=True,
            )
            for chunk in stream:
                self.response_ready.emit(chunk['message']['content'])
        except Exception as e:
            self.response_ready.emit(f"Error: {str(e)}")
