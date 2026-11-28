# J.A.R.V.I.S.

A local-first personal assistant with a streaming terminal UI, optional voice, and searchable document and conversation memory. Each model stage is selected in TOML. Run inference with llama.cpp, connect to compatible HTTP providers, or try the offline demo without downloading weights.

## Try the offline demo

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run these commands from the repository.

```sh
uv sync --locked --python 3.13
uv run --locked jarvis --demo --prompt "Hello, JARVIS"
uv run --locked jarvis --demo --prompt "demo:clock"
```

The prompts show streaming text and a tool round trip. To see document memory, run `uv run --locked jarvis --demo` and enter `/ingest README.md` followed by `/search embedding model`. JARVIS prints ranked excerpts with their source and vector distance. Demo state is temporary.

## Run with models

### Managed llama.cpp

Install `llama-server` from [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) and put it on PATH. Save a chat GGUF and an embedding GGUF under `models/`. These weights are good for a small test. [SmolLM2-135M Instruct GGUF](https://huggingface.co/QuantFactory/SmolLM2-135M-Instruct-GGUF) · [BGE Small v1.5 GGUF](https://huggingface.co/ggml-org/bge-small-en-v1.5-Q8_0-GGUF)

Save this as `jarvis.local.toml` and adjust the filenames to match your downloads.

```toml
[llm]
mode = "managed"
tools = false

[llm.managed]
llm_model = "models/chat.gguf"
embed_model = "models/embed.gguf"
embed_pooling = "cls"
```

The example sets CLS pooling for BGE Small and disables native tool calling for SmolLM2. For another embedding model, set the pooling type expected by that model. Use `tools = true` with a chat model and template that support OpenAI-style function calling. You can also set `llama_cpp_path` to a binary or build directory. [llama.cpp server options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)

```sh
uv run --locked jarvis --config jarvis.local.toml
```

JARVIS starts both servers on loopback, waits for readiness, and stops them on exit. Set `embeddings.provider = "none"` for chat alone. Use `embeddings.mode = "connect"` to keep embeddings external while managing chat locally, or `"managed"` to manage embeddings alongside an external chat provider.

### Connect to existing endpoints

The checked-in `jarvis.toml` connects to local chat on port 8080 and embeddings on port 8081. For external providers or servers with several models, set each endpoint and model explicitly.

```toml
[llm]
provider = "openai"
base_url = "https://chat.example.com/v1"
model = "my-chat-model"
api_key_env = "JARVIS_CHAT_API_KEY"

[embeddings]
provider = "openai"
base_url = "https://embeddings.example.com/v1"
model = "my-embedding-model"
api_key_env = "JARVIS_EMBED_API_KEY"
```

Supply credentials through the environment. An unset `api_key_env` configures an anonymous endpoint. A single-model llama.cpp chat server can choose its loaded model. Embeddings discover the model through `/v1/models` when exactly one is advertised. For chat models that expect `max_completion_tokens` or reject a custom temperature, set `llm.token_parameter = "max_completion_tokens"` or `llm.send_temperature = false`. [Chat Completions parameters](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)

| Stage | Provider choices |
| --- | --- |
| Chat | OpenAI-compatible SSE/JSON, including managed llama.cpp, or offline demo |
| Embeddings | OpenAI-compatible, offline demo, or disabled |
| Session summary | Extractive summary by default, reuse chat, or a separate OpenAI-compatible model |
| Wake word | Press Enter, or openWakeWord ONNX |
| Voice activity | Energy detection or Silero streaming ONNX |
| Speech to text | faster-whisper, NVIDIA NeMo (including Canary), or OpenAI-compatible |
| Text to speech | Kokoro, OpenAI-compatible WAV, or disabled |

## Enable voice

```sh
uv sync --locked --extra voice --extra whisper
uv run --locked jarvis --config jarvis.local.toml --voice
```

Press Enter to speak. The default STT backend is faster-whisper `base` on CPU with INT8 and downloads its weights on first use. Use the `--transcribe path/to/clip.wav` command to test STT on a mono 16 kHz 16-bit WAV file. Microphone mode uses the system audio devices and requires PortAudio where the sounddevice wheel lacks a bundled copy. [sounddevice installation](https://python-sounddevice.readthedocs.io/en/latest/installation.html)

See the [voice settings and optional dependencies](docs/architecture.md#voice) for wake words, Silero, Canary, and Kokoro.

## Use the terminal

| Command | What it does |
| --- | --- |
| `/ingest <path>`, `/search <query>` | Index a text or PDF document and search its passages |
| `/corpus`, `/forget <name>` | List sources and remove a named document from all indexes |
| `/context`, `/projects`, `/memory` | Inspect context files, project files, and memory counts |
| `/history`, `/export [path]`, `/clear` | Review, export, or clear the current conversation |
| `/tools`, `/config`, `/help` | Inspect available tools, settings, and commands |

Configuration precedence is `--config`, `JARVIS_CONFIG`, `./jarvis.toml`, then `~/.config/jarvis/jarvis.toml`. The data directory defaults to `data/` next to the selected configuration. Use `data_dir` or `JARVIS_DATA_DIR` to move it. Local command execution and arbitrary file access are off by default. When you enable them with `tools.confirm_local`, an interactive terminal asks for approval on each call. Set `tools.network = false` to disable search, web, and weather tools.

## Build and verify

```sh
uv sync --locked --extra dev
uv run --no-sync ruff check jarvis tests
uv run --no-sync pytest
uv build
```

GitHub Actions tests Python 3.11–3.13 on Linux and runs additional jobs on macOS and Windows. The build job installs the wheel into a clean environment, runs the offline demo, and uploads the wheel and source distribution.

[Architecture](docs/architecture.md) · [Performance](docs/performance.md) · [Release plan](docs/release-plan.md) · [Apache 2.0 license](LICENSE)
