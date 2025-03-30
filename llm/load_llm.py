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
    n_ctx=512,
    n_threads=16,
    n_gpu_layers=16,
    kv_offload=True
)

stop_sequences = ["\nUser:", "\nAI:", "\nAssistant:"]

conversation_history = ""
load_memory = input("Do you want to load previous conversation history? (y/n): ")

if load_memory.lower() == "y":
    print("Loading previous conversation history...")

    # Load previous conversation history if available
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


log_conversation = input("Do you want to log conversation? (y/n): ")

if log_conversation.lower() == 'y':
    print("Conversation will be logged...")

try:
    print("Starting conversation...")
    while True:
        try:
            Question = input("\nEnter your question: ")

            # Append user input to conversation history
            conversation_history += f" User: {Question}\nAssistant:"

            response = model(
                conversation_history,
                max_tokens=1000,
                stop=stop_sequences,
                stream=True
            )

            # For collecting the full response
            full_response = ""

            for output in response:
                token = output["choices"][0]["text"]
                print(token, end="", flush=True)

                # Append to our full response
                full_response += token

            print()
            # Append the model's response to conversation history
            conversation_history += f" {full_response}\n"

            if log_conversation.lower() == 'y':
                StoreResponses(log_file, text_file).log_interaction(Question, full_response)

            print(full_response)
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
        save_conversation = input("Do you want to save the conversation history? (y/n): ")
        if save_conversation.lower() == "y":
            print("Saving conversation history...")
            StoreResponses(log_file, text_file).compile_chat_history()


            print("Generating summary...")
            summary = summarize_log(text_file)

            with open(summarized_log_path, "w", encoding="utf-8") as f:
                f.write(summary if summary else conversation_history)
            print("Summary saved successfully.")
        else:
            print("Conversation history not saved.")



        # Explicitly clean up the model to avoid the error on exit
        print("Cleaning up model resources...")
        del model

    except Exception as e:
        print(f"Error during cleanup: {str(e)}")