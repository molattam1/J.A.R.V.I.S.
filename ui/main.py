import sys
from PyQt6.QtGui import QPalette, QColor
from PyQt6.QtWidgets import QApplication
from gui import MainWindow
from model_load import start_ollama_server, stop_ollama_server

# --- Main Function ---
def main():
    start_ollama_server()  # Start Ollama before launching GUI

    app = QApplication(sys.argv)
    app.setStyle('Fusion')

    dark_palette = QPalette()
    dark_palette.setColor(QPalette.ColorRole.Window, QColor(32, 33, 35))
    dark_palette.setColor(QPalette.ColorRole.WindowText, QColor(220, 220, 220))
    dark_palette.setColor(QPalette.ColorRole.Base, QColor(32, 33, 35))
    dark_palette.setColor(QPalette.ColorRole.AlternateBase, QColor(52, 53, 55))
    dark_palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(220, 220, 220))
    dark_palette.setColor(QPalette.ColorRole.ToolTipText, QColor(220, 220, 220))
    dark_palette.setColor(QPalette.ColorRole.Text, QColor(220, 220, 220))
    dark_palette.setColor(QPalette.ColorRole.Button, QColor(52, 53, 55))
    dark_palette.setColor(QPalette.ColorRole.ButtonText, QColor(220, 220, 220))
    dark_palette.setColor(QPalette.ColorRole.BrightText, QColor(255, 0, 0))
    app.setPalette(dark_palette)

    window = MainWindow()

    # Ensure Ollama stops when the application exits
    def on_exit():
        stop_ollama_server()

    app.aboutToQuit.connect(on_exit)  # Stop Ollama on app close

    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
