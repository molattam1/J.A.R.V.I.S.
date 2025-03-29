import os
import time

import llama_cpp

from memory.store_responses import StoreResponses
from memory.summarize_log import summarize_log

log_file = "/home/finch/J.A.R.V.I.S./llm/docs/log_file.json"
text_file = "/home/finch/J.A.R.V.I.S./llm/docs/text_file.txt"
summarized_log_path = "/home/finch/J.A.R.V.I.S./llm/docs/summarized_log.txt"

model = llama_cpp.Llama(
    model_path="/home/finch/models/Phi-3.1-mini-128k-instruct-GGUF/Phi-3.1-mini-128k-instruct-Q4_K_M.gguf",
    n_ctx=2048,
    n_threads=8,
    n_gpu_layers=-1
)

stop_sequences = ["\nUser:", "\nAI:", "\nAssistant:", "\n"]

# Load previous conversation history if available
conversation_history = ""
if os.path.exists(summarized_log_path) and os.path.getsize(summarized_log_path) > 0:
    try:
        with open(summarized_log_path, "r", encoding="utf-8") as f:
            conversation_history = f.read()
        print("Loaded previous conversation history.")
    except Exception as e:
        print(f"Error loading conversation history: {str(e)}")
        conversation_history = ""
else:
    print("No previous history found. Starting new conversation.")
    # Create the file if it doesn't exist
    with open(summarized_log_path, "w", encoding="utf-8") as f:
        f.write(conversation_history)

print("Conversation history:", conversation_history)
print("Starting conversation...")

try:
    while True:
        try:
            Question = input("\nEnter your question: ")

            # Append user input to conversation history
            conversation_history += f"User: {Question}\nAssistant:"

            response = model(
                conversation_history,
                max_tokens=1000,
                stop=stop_sequences
            )

            answer = response["choices"][0]["text"].strip()

            # Append the model's response to conversation history
            conversation_history += f" {answer}\n"

            StoreResponses(log_file, text_file).log_interaction(Question, answer)

            print(answer)
            time.sleep(0.5)

        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"Error during conversation: {str(e)}")

except Exception as e:
    print(f"Critical error: {str(e)}")
finally:
    # Always execute these cleanup operations
    try:
        print("Saving conversation history...")
        StoreResponses(log_file, text_file).compile_chat_history()

        print("Generating summary...")
        summary = summarize_log(text_file)

        with open(summarized_log_path, "w", encoding="utf-8") as f:
            f.write(summary if summary else conversation_history)

        print("Summary saved successfully.")

        # Explicitly clean up the model to avoid the error on exit
        print("Cleaning up model resources...")
        del model

    except Exception as e:
        print(f"Error during cleanup: {str(e)}")