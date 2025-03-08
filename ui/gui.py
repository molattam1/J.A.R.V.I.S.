import markdown2
from PyQt6.QtWidgets import (
    QVBoxLayout, QHBoxLayout,
    QLineEdit, QPushButton, QWidget, QListWidget, QListWidgetItem, QLabel, QComboBox
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWebEngineWidgets import QWebEngineView
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QMainWindow, QSplitter
from model_load import OllamaResponseThread, stop_ollama_server


# --- Chat History Sidebar ---
class ChatHistorySidebar(QWidget):
    new_chat_requested = pyqtSignal()
    session_selected = pyqtSignal(str)  # Emit session ID
    
    def __init__(self):
        super().__init__()
        self.initUI()
        
    def initUI(self):
        layout = QVBoxLayout()
        self.new_chat_button = QPushButton("New Chat")
        self.new_chat_button.setStyleSheet("""
            QPushButton {
                background-color: #10a37f;
                color: white;
                padding: 10px;
                border: none;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #0e8c6a;
            }
        """)
        self.new_chat_button.clicked.connect(lambda: self.new_chat_requested.emit())
        layout.addWidget(self.new_chat_button)
        
        self.chat_list = QListWidget()
        self.chat_list.setStyleSheet("""
            QListWidget {
                background-color: #202123;
                color: white;
                border: none;
            }
            QListWidget::item {
                padding: 10px;
                border-bottom: 1px solid #3e4042;
            }
            QListWidget::item:selected {
                background-color: #343541;
            }
        """)
        self.chat_list.itemClicked.connect(self.on_item_clicked)
        layout.addWidget(self.chat_list)
        
        self.setLayout(layout)
        
    def add_session(self, session_id, title):
        item = QListWidgetItem(title)
        item.setData(Qt.ItemDataRole.UserRole, session_id)
        self.chat_list.addItem(item)
        
    def on_item_clicked(self, item):
        session_id = item.data(Qt.ItemDataRole.UserRole)
        self.session_selected.emit(session_id)

# --- Chat Widget with Model Dropdown and QWebEngineView ---
class ChatWidget(QWidget):
    # Emits session updates so MainWindow can store history
    session_updated = pyqtSignal(str, list)
    
    def __init__(self):
        super().__init__()
        self.current_session_id = None
        self.chat_history = []  # List of messages: each is {"sender": str, "message": str}
        self.ai_message_count = 0  # For unique streaming container IDs
        self.current_ai_message = ""
        self.current_ai_id = ""
        self.initUI()
        
    def initUI(self):
        layout = QVBoxLayout()
        
        # Header with model dropdown
        header_layout = QHBoxLayout()
        model_label = QLabel("Model:")
        self.model_dropdown = QComboBox()
        self.model_dropdown.addItems(["llama3.2", "phi4", "mistral"])
        header_layout.addWidget(model_label)
        header_layout.addWidget(self.model_dropdown)
        header_layout.addStretch()
        layout.addLayout(header_layout)
        
        self.chat_display = QWebEngineView()
        self.chat_display.setHtml(self.initial_html())
        layout.addWidget(self.chat_display)
        
        input_layout = QHBoxLayout()
        self.input_field = QLineEdit()
        self.input_field.setStyleSheet("""
            QLineEdit {
                background-color: #343541;
                color: white;
                padding: 10px;
                border: none;
            }
        """)
        self.send_button = QPushButton("Send")
        self.send_button.setStyleSheet("""
            QPushButton {
                background-color: #10a37f;
                color: white;
                padding: 10px;
                border: none;
            }
            QPushButton:hover {
                background-color: #0e8c6a;
            }
        """)
        input_layout.addWidget(self.input_field)
        input_layout.addWidget(self.send_button)
        layout.addLayout(input_layout)
        
        self.setLayout(layout)
        
        self.send_button.clicked.connect(self.send_message)
        self.input_field.returnPressed.connect(self.send_message)
        
    def initial_html(self):
        return """
        <html>
        <head>
            <meta charset="utf-8">
            <script type="text/x-mathjax-config">
            MathJax.Hub.Config({
                tex2jax: {inlineMath: [['$', '$'], ['\\(', '\\)']]}
            });
            </script>
            <script src="https://cdnjs.cloudflare.com/ajax/libs/mathjax/2.7.5/MathJax.js?config=TeX-AMS_HTML" async></script>
            <style>
            body { background-color: #343541; color: white; font-family: 'Segoe UI', sans-serif; padding: 15px; }
            .sender { font-weight: bold; }
            .message { margin-bottom: 15px; }
            </style>
        </head>
        <body>
            <div id="chat"></div>
        </body>
        </html>
        """
        
    def load_session(self, session_id, history):
        self.current_session_id = session_id
        self.chat_history = history.copy()
        self.refresh_chat_display()
        
    def refresh_chat_display(self):
        chat_html = ""
        for msg in self.chat_history:
            chat_html += f"<div class='message'><span class='sender'>{msg['sender']}:</span> {msg['message']}</div>"
        script = f"""
        var chatDiv = document.getElementById('chat');
        chatDiv.innerHTML = `{chat_html}`;
        MathJax.Hub.Queue(["Typeset", MathJax.Hub, chatDiv]);
        """
        self.chat_display.page().runJavaScript(script)
        
    def append_message(self, sender, message, stream_id=None):
        if stream_id:
            html_message = f"<div id='{stream_id}'></div>"
        else:
            html_message = markdown2.markdown(message, extras=['fenced-code-blocks'])
        script = f"""
        var chatDiv = document.getElementById('chat');
        var newMessage = document.createElement('div');
        newMessage.className = 'message';
        newMessage.innerHTML = "<span class='sender'>{sender}:</span> " + `{html_message}`;
        chatDiv.appendChild(newMessage);
        MathJax.Hub.Queue(["Typeset", MathJax.Hub, chatDiv]);
        """
        self.chat_display.page().runJavaScript(script)
        # Update history if this is a final (non-streaming) message
        if not stream_id:
            self.chat_history.append({"sender": sender, "message": message})
            self.session_updated.emit(self.current_session_id, self.chat_history)
        
    def send_message(self):
        message = self.input_field.text().strip()
        if not message:
            return
        # Append user message
        self.append_message("User", message)
        self.input_field.clear()
        
        # Prepare a new streaming container for AI response
        self.ai_message_count += 1
        stream_id = f"current_ai_{self.ai_message_count}"
        self.current_ai_message = ""
        self.current_ai_id = stream_id
        self.append_message("AI", "", stream_id=stream_id)
        
        # Start streaming thread using the selected model
        current_model = self.model_dropdown.currentText()
        self.ollama_thread = OllamaResponseThread(message, current_model)
        self.ollama_thread.response_ready.connect(self.handle_ai_response)
        self.ollama_thread.start()
        
    def handle_ai_response(self, token):
        self.current_ai_message += token
        script = f"""
        var aiDiv = document.getElementById('{self.current_ai_id}');
        if(aiDiv) {{
        aiDiv.innerHTML = `{self.current_ai_message}`;
        MathJax.Hub.Queue(["Typeset", MathJax.Hub, aiDiv.parentElement]);
        }}
        """
        self.chat_display.page().runJavaScript(script)
        # Update the last AI message in history in real time
        if self.chat_history and self.chat_history[-1]['sender'] == "AI":
            self.chat_history[-1]['message'] = self.current_ai_message
        else:
            self.chat_history.append({"sender": "AI", "message": self.current_ai_message})
        self.session_updated.emit(self.current_session_id, self.chat_history)
# --- Chat History Sidebar ---
class ChatHistorySidebar(QWidget):
    new_chat_requested = pyqtSignal()
    session_selected = pyqtSignal(str)  # Emit session ID
    
    def __init__(self):
        super().__init__()
        self.initUI()
        
    def initUI(self):
        layout = QVBoxLayout()
        self.new_chat_button = QPushButton("New Chat")
        self.new_chat_button.setStyleSheet("""
            QPushButton {
                background-color: #10a37f;
                color: white;
                padding: 10px;
                border: none;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #0e8c6a;
            }
        """)
        self.new_chat_button.clicked.connect(lambda: self.new_chat_requested.emit())
        layout.addWidget(self.new_chat_button)
        
        self.chat_list = QListWidget()
        self.chat_list.setStyleSheet("""
            QListWidget {
                background-color: #202123;
                color: white;
                border: none;
            }
            QListWidget::item {
                padding: 10px;
                border-bottom: 1px solid #3e4042;
            }
            QListWidget::item:selected {
                background-color: #343541;
            }
        """)
        self.chat_list.itemClicked.connect(self.on_item_clicked)
        layout.addWidget(self.chat_list)
        
        self.setLayout(layout)
        
    def add_session(self, session_id, title):
        item = QListWidgetItem(title)
        item.setData(Qt.ItemDataRole.UserRole, session_id)
        self.chat_list.addItem(item)
        
    def on_item_clicked(self, item):
        session_id = item.data(Qt.ItemDataRole.UserRole)
        self.session_selected.emit(session_id)

# --- Chat Widget with Model Dropdown and QWebEngineView ---
class ChatWidget(QWidget):
    # Emits session updates so MainWindow can store history
    session_updated = pyqtSignal(str, list)
    
    def __init__(self):
        super().__init__()
        self.current_session_id = None
        self.chat_history = []  # List of messages: each is {"sender": str, "message": str}
        self.ai_message_count = 0  # For unique streaming container IDs
        self.current_ai_message = ""
        self.current_ai_id = ""
        self.initUI()
        
    def initUI(self):
        layout = QVBoxLayout()
        
        # Header with model dropdown
        header_layout = QHBoxLayout()
        model_label = QLabel("Model:")
        self.model_dropdown = QComboBox()
        self.model_dropdown.addItems(["llama3.2", "phi4", "mistral"])
        header_layout.addWidget(model_label)
        header_layout.addWidget(self.model_dropdown)
        header_layout.addStretch()
        layout.addLayout(header_layout)
        
        self.chat_display = QWebEngineView()
        self.chat_display.setHtml(self.initial_html())
        layout.addWidget(self.chat_display)
        
        input_layout = QHBoxLayout()
        self.input_field = QLineEdit()
        self.input_field.setStyleSheet("""
            QLineEdit {
                background-color: #343541;
                color: white;
                padding: 10px;
                border: none;
            }
        """)
        self.send_button = QPushButton("Send")
        self.send_button.setStyleSheet("""
            QPushButton {
                background-color: #10a37f;
                color: white;
                padding: 10px;
                border: none;
            }
            QPushButton:hover {
                background-color: #0e8c6a;
            }
        """)
        input_layout.addWidget(self.input_field)
        input_layout.addWidget(self.send_button)
        layout.addLayout(input_layout)
        
        self.setLayout(layout)
        
        self.send_button.clicked.connect(self.send_message)
        self.input_field.returnPressed.connect(self.send_message)
        
    def initial_html(self):
        return """
        <html>
        <head>
            <meta charset="utf-8">
            <script type="text/x-mathjax-config">
            MathJax.Hub.Config({
                tex2jax: {inlineMath: [['$', '$'], ['\\(', '\\)']]}
            });
            </script>
            <script src="https://cdnjs.cloudflare.com/ajax/libs/mathjax/2.7.5/MathJax.js?config=TeX-AMS_HTML" async></script>
            <style>
            body { background-color: #343541; color: white; font-family: 'Segoe UI', sans-serif; padding: 15px; }
            .sender { font-weight: bold; }
            .message { margin-bottom: 15px; }
            </style>
        </head>
        <body>
            <div id="chat"></div>
        </body>
        </html>
        """
        
    def load_session(self, session_id, history):
        self.current_session_id = session_id
        self.chat_history = history.copy()
        self.refresh_chat_display()
        
    def refresh_chat_display(self):
        chat_html = ""
        for msg in self.chat_history:
            chat_html += f"<div class='message'><span class='sender'>{msg['sender']}:</span> {msg['message']}</div>"
        script = f"""
        var chatDiv = document.getElementById('chat');
        chatDiv.innerHTML = `{chat_html}`;
        MathJax.Hub.Queue(["Typeset", MathJax.Hub, chatDiv]);
        """
        self.chat_display.page().runJavaScript(script)
        
    def append_message(self, sender, message, stream_id=None):
        if stream_id:
            html_message = f"<div id='{stream_id}'></div>"
        else:
            html_message = markdown2.markdown(message, extras=['fenced-code-blocks'])
        script = f"""
        var chatDiv = document.getElementById('chat');
        var newMessage = document.createElement('div');
        newMessage.className = 'message';
        newMessage.innerHTML = "<span class='sender'>{sender}:</span> " + `{html_message}`;
        chatDiv.appendChild(newMessage);
        MathJax.Hub.Queue(["Typeset", MathJax.Hub, chatDiv]);
        """
        self.chat_display.page().runJavaScript(script)
        # Update history if this is a final (non-streaming) message
        if not stream_id:
            self.chat_history.append({"sender": sender, "message": message})
            self.session_updated.emit(self.current_session_id, self.chat_history)
        
    def send_message(self):
        message = self.input_field.text().strip()
        if not message:
            return
        # Append user message
        self.append_message("User", message)
        self.input_field.clear()
        
        # Prepare a new streaming container for AI response
        self.ai_message_count += 1
        stream_id = f"current_ai_{self.ai_message_count}"
        self.current_ai_message = ""
        self.current_ai_id = stream_id
        self.append_message("AI", "", stream_id=stream_id)
        
        # Start streaming thread using the selected model
        current_model = self.model_dropdown.currentText()
        self.ollama_thread = OllamaResponseThread(message, current_model)
        self.ollama_thread.response_ready.connect(self.handle_ai_response)
        self.ollama_thread.start()
        
    def handle_ai_response(self, token):
        self.current_ai_message += token
        script = f"""
        var aiDiv = document.getElementById('{self.current_ai_id}');
        if(aiDiv) {{
        aiDiv.innerHTML = `{self.current_ai_message}`;
        MathJax.Hub.Queue(["Typeset", MathJax.Hub, aiDiv.parentElement]);
        }}
        """
        self.chat_display.page().runJavaScript(script)
        # Update the last AI message in history in real time
        if self.chat_history and self.chat_history[-1]['sender'] == "AI":
            self.chat_history[-1]['message'] = self.current_ai_message
        else:
            self.chat_history.append({"sender": "AI", "message": self.current_ai_message})
        self.session_updated.emit(self.current_session_id, self.chat_history)

# --- Main Window ---
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("J.A.R.V.I.S.")
        self.resize(1200, 800)
        self.chat_sessions = {}  # session_id -> list of messages
        self.current_session_id = None

        main_splitter = QSplitter(Qt.Orientation.Horizontal)

        # Sidebar for chat history
        self.chat_history_sidebar = ChatHistorySidebar()
        main_splitter.addWidget(self.chat_history_sidebar)

        # Chat widget
        self.chat_widget = ChatWidget()
        main_splitter.addWidget(self.chat_widget)

        main_splitter.setSizes([250, 950])
        self.setCentralWidget(main_splitter)
        self.setStyleSheet("""
            QMainWindow { background-color: #202123; }
            QWidget { background-color: #202123; }
        """)

        # Connect sidebar signals
        self.chat_history_sidebar.new_chat_requested.connect(self.new_chat)
        self.chat_history_sidebar.session_selected.connect(self.load_session)
        self.chat_widget.session_updated.connect(self.update_session)

        # Start with a new chat session
        self.new_chat()

    def closeEvent(self, event):
        """Ensure Ollama stops when the window is closed."""
        stop_ollama_server()  # Stop Ollama on exit
        event.accept()  # Ensure window closes properly
        
    def new_chat(self):
        session_id = f"session_{len(self.chat_sessions) + 1}"
        self.chat_sessions[session_id] = []
        self.current_session_id = session_id
        self.chat_history_sidebar.add_session(session_id, f"Chat {len(self.chat_sessions)}")
        self.chat_widget.load_session(session_id, self.chat_sessions[session_id])
        
    def load_session(self, session_id):
        if session_id in self.chat_sessions:
            self.current_session_id = session_id
            self.chat_widget.load_session(session_id, self.chat_sessions[session_id])
            
    def update_session(self, session_id, history):
        self.chat_sessions[session_id] = history