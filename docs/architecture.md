# Architecture

```mermaid
flowchart LR
    CLI[Terminal] --> Brain[Conversation pipeline]
    Mic[Microphone] --> Wake[Wake or press Enter]
    Wake --> VAD[Voice activity]
    VAD --> STT[Speech recognition]
    STT --> Brain
    Brain <--> Chat[Chat provider]
    Brain <--> Tools[Tools]
    Brain <--> Memory[Context and SQLite memory]
    Memory <--> Embeddings[Embedding provider]
    Brain --> TTS[Optional speech output]
    Brain --> Summary[Session summarizer]
    Summary --> Memory
```

`jarvis.app.open_brain` assembles providers, storage, and optional llama.cpp processes and owns their lifetime. `jarvis.brain.Brain` accepts the chat and embedding provider interfaces in `jarvis.brain.llm`. Both transports use the same context assembly, tool decisions, streaming response, and session persistence. Text and reasoning tokens are distinct events. Tool calls are assembled across SSE chunks and executed for up to five rounds. Set `llm.tools = false` for chat models without native function calling. The terminal can display provider-supplied reasoning with F2 or `/thinking`.

## Memory and configuration

`live_context.md` and matching `projects/*.md` supply file context from the configured data directory. JARVIS combines the current conversation and relevant file context with similar sessions and passages from `memory.db`. The embedding provider sets an index identity and SQLite records its vector dimension on the first write. Distinct models get separate vector tables even when their dimensions match. Switching back to an older configuration selects that model's existing index.

By default, the identity uses the embedding endpoint and model ID. For managed llama.cpp it uses the model path, file metadata, and pooling setting. Set `embeddings.index` explicitly when an endpoint changes its model behind a stable name, or to give the same model a stable identity across deployments. Adjust `embeddings.chunk_chars`, `embeddings.chunk_overlap`, and `embeddings.batch_size` for a provider with smaller input limits. Re-ingesting the same filename replaces its previous passages in the selected index in one transaction. `/forget` removes that filename from every index.

Existing SQLite databases keep their original `sessions` and `corpus` tables. To search those vectors, point `JARVIS_DATA_DIR` at the original data directory and choose the original embedding model with `embeddings.index = "legacy"`. Match the model and its vector dimension. Sessions remain available for recent keyword recall across older and newer indexes. With embeddings disabled or unreachable, JARVIS saves the raw conversation and extractive summary in SQLite and can still use live context and project files.

Use `[summary]` with `provider = "chat"` to reuse the conversation provider for a generated summary. Use `provider = "openai"` with `base_url`, `model`, and optional `api_key_env` to select a separate model. Both have a configurable summary timeout and fall back to extraction. Hosted providers receive the relevant context or audio that the configured stage processes.

## Voice

The microphone supplies 16 kHz mono PCM. The transport opens one input stream per utterance and closes it before transcription or playback. `voice.silence_seconds`, `voice.start_timeout`, and `voice.max_seconds` bound recording after activation. Set `voice.input_device` and `voice.output_device` to a name or numeric index. List audio devices with `uv run --no-sync python -m sounddevice`.

- **Wake word.** Add the `wake` extra and run `uv run --no-sync python -c 'import openwakeword.utils; openwakeword.utils.download_models(model_names=["hey_jarvis"])'`. Set `voice.wake.provider = "openwakeword"` and `voice.wake.model = "hey_jarvis"` or use a compatible custom ONNX path. On Linux, the published openWakeWord package requires a `tflite-runtime` wheel, so use Python 3.11 on a supported Linux architecture when installing `wake`. [openWakeWord setup](https://github.com/dscripka/openWakeWord)
- **Voice activity.** The default energy detector uses `voice.vad.threshold = 0.02`. For a neural detector, add the `vad` extra, download the streaming ONNX model, and set `voice.vad.provider = "silero"`, `voice.vad.model = "models/silero_vad.onnx"`, and `voice.vad.threshold = 0.5`. [Silero streaming ONNX model](https://github.com/snakers4/silero-vad/blob/v6.3/src/silero_vad/data/silero_vad.onnx)
- **Speech to text.** The `whisper` extra accepts a faster-whisper size, a CTranslate2 repository, or a local model directory. Set `voice.stt.device` and `voice.stt.compute_type` for the selected hardware. The `nemo` backend uses a separately provisioned NVIDIA NeMo ASR environment. Set `voice.stt.provider = "nemo"` and `voice.stt.model = "nvidia/canary-180m-flash"` or the path to a local `.nemo` checkpoint. Set `voice.stt.language` for a specific Canary language. Use a Python environment compatible with both packages. [faster-whisper model usage](https://github.com/SYSTRAN/faster-whisper) · [NVIDIA NeMo ASR](https://github.com/NVIDIA/NeMo)
- **Speech output.** To enable Kokoro, add the `kokoro` extra and set `voice.tts.provider = "kokoro"`, `voice.tts.model = "hexgrad/Kokoro-82M"`, `voice.tts.language = "b"`, and `voice.tts.voice = "bf_isabella"`. `voice.tts.device` defaults to CPU. For English, install the spaCy model below. [Kokoro](https://github.com/hexgrad/kokoro)
- **HTTP audio.** Set `voice.stt.provider` or `voice.tts.provider` to `"openai"` and configure `base_url`, `model`, and optional `api_key_env` in that section. Speech output also requires `voice` and expects 16-bit PCM WAV from the configured endpoint.

After syncing the `kokoro` extra, install the language model for English speech.

```sh
uv pip install 'https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl'
```

Run voice with `uv run --no-sync jarvis --config jarvis.local.toml --voice` after setup. Pass `--python /path/to/python` to `uv pip install` if you use a separate environment. [spaCy English model](https://github.com/explosion/spacy-models/releases/tag/en_core_web_sm-3.8.0)

The CLI and voice transport can run independently of each other. A new transport can use the same `open_brain` context manager and `think_stream` event interface.

## Package and release

The wheel contains the `jarvis` package and console script. Use a local TOML file with `--config` or the user-configuration location for a wheel install. Runtime files and model weights live outside distribution artifacts. The build workflow is documented in the [uv GitHub Actions guide](https://docs.astral.sh/uv/guides/integration/github/).
