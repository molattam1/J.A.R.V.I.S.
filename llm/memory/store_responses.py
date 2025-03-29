import json
import os
from typing import cast

class StoreResponses:
    def __init__(self, log_file: str, text_file: str):
        self.log_file = log_file
        self.text_file = text_file
        self._initialize_log()

    def _initialize_log(self):
        """Ensures the log file exists and is properly initialized."""
        if not os.path.exists(self.log_file) or os.path.getsize(self.log_file) == 0:
            with open(self.log_file, 'w', encoding='utf-8') as file:
                json.dump([], cast('SupportsWrite[str]', file))

    def log_interaction(self, user_input: str, assistant_response: str):
        """Logs a user-assistant interaction to the log file."""
        try:
            with open(self.log_file, 'r', encoding='utf-8') as file:
                chat_log = json.load(file)
        except (json.JSONDecodeError, FileNotFoundError):
            chat_log = []  # Reset if file is corrupted

        chat_log.append({'User': user_input, 'Assistant': assistant_response})

        with open(self.log_file, 'w', encoding='utf-8') as file:
            json.dump(chat_log, cast('SupportsWrite[str]', file), indent=4, ensure_ascii=False)

    def compile_chat_history(self):
        """Compiles chat history into from json to a text file."""
        try:
            with open(self.log_file, 'r', encoding='utf-8') as file:
                chat_log = json.load(file)
        except (json.JSONDecodeError, FileNotFoundError):
            chat_log = []

        with open(self.text_file, 'w', encoding='utf-8') as file:
            for entry in chat_log:
                file.write(f'User: {entry["User"]}\n')
                file.write(f'Assistant: {entry["Assistant"]}\n\n')