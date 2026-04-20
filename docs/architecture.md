# JARVIS — Architecture & Implementation State
*Last updated: v1 implementation complete*

---

## Overview

Fully local personal AI assistant. One process, one context window, one loop. No frameworks, no orchestration layers, no cloud. Every request goes: CLI input → Brain assembles context → LLM generates → tool execution if needed → streamed response.

**Stack:** Python 3.12+, uv, llama.cpp (OpenAI-compatible), httpx, sqlite + sqlite-vec, rich

---

## Directory Layout

```
J.A.R.V.I.S./
├── jarvis/
│   ├── __init__.py
│   ├── main.py                   # entry point: asyncio.run(cli_main())
│   ├── brain/
│   │   ├── __init__.py           # Brain class — context assembly + think loop
│   │   └── llm.py                # LLMClient — generate(), stream(), embed()
│   ├── memory/
│   │   ├── __init__.py           # All 4 memory layers, DB lifecycle, search
│   │   ├── session.py            # Re-exports save_session, search_sessions
│   │   └── corpus.py             # ingest() + _chunk() for RAG ingestion
│   ├── tools/
│   │   └── __init__.py           # shell, note, stats, web, recall + execute_tool()
│   └── transport/
│       ├── __init__.py
│       ├── cli.py                # CLITransport + all slash command handlers
│       └── voice/                # v3 — not yet active
│           ├── stt/              # pipeline.py, transcription.py, vad.py, wakeword.py
│           ├── tts/              # tts.py (Kokoro)
│           └── utils/            # recorder.py, normalizer.py
├── data/
│   ├── live_context.md           # Layer 1 — always loaded into every prompt
│   ├── memory.db                 # sqlite-vec DB (sessions + corpus + projects tables)
│   ├── notes/                    # saved by the `note` tool
│   └── projects/                 # Layer 4 — per-venture .md files
├── docs/
│   ├── architecture.md           # this file
│   └── performance.md            # VRAM benchmarks
├── legacy/
│   └── llm_v1/                   # original prototype — reference only
├── pyproject.toml
├── uv.lock
└── .python-version               # 3.12
```

---

## Dependency Graph

```
main.py
  └── transport/cli.py
        ├── memory/__init__.py  (init_db)
        └── brain/__init__.py   (Brain)
              ├── brain/llm.py        (LLMClient)
              ├── memory/__init__.py  (get_live_context, scan_projects,
              │                        load_project_file, search_sessions,
              │                        search_corpus, save_session)
              └── tools/__init__.py   (execute_tool)

memory/corpus.py
  └── memory/__init__.py  (_connect, save_corpus_chunk, search_corpus)
```

---

## Entry Point

**`jarvis/main.py`**

```python
def main() -> None:
    asyncio.run(cli_main())        # cli_main = transport.cli.main
```

Called via `uv run jarvis` (registered in pyproject.toml scripts).

---

## Brain (`jarvis/brain/`)

### `LLMClient` — `brain/llm.py`

Talks to a llama.cpp server running on `localhost:8080` (OpenAI-compatible).

| Method | Description |
|--------|-------------|
| `generate(messages, temperature, max_tokens) → str` | Blocking call, returns full response string |
| `stream(messages, temperature, max_tokens) → AsyncIterator[str]` | SSE streaming, yields tokens as they arrive |
| `embed(texts: list[str]) → list[list[float]]` | Batch embed via `/v1/embeddings`, returns 384-dim vectors (bge-small-en-v1.5) |
| `close() → None` | Closes underlying httpx.AsyncClient |

**Design notes:**
- `httpx.AsyncClient` is lazy-initialized on first use, not at import time
- `embed_url` defaults to `base_url` but can be overridden if embeddings run on a separate port
- Timeout: 300s (handles long generations)

---

### `Brain` — `brain/__init__.py`

Single instance per session, owned by the transport layer.

**State:**
- `llm: LLMClient` — owns the HTTP client
- `current_session_turns: list[dict]` — in-memory turn history for the current session

**Context assembly — `assemble_context(user_query)`**

Runs all 4 memory layers in order, building a markdown context string:

```
Layer 1  live_context.md          always included (~500 chars)
Layer 4  data/projects/<name>.md  loaded whole if project name found in query
Layer 2  sessions vec0            KNN search (k=3) on query embedding
Layer 3  corpus vec0              KNN search (k=5) on query embedding
         current session turns    compacted to ~4000 char budget
```

Layers 2 & 3 silently no-op if the embedding server is unreachable — the rest still works.

**Project detection — `_extract_project_names(query)`**

Calls `scan_projects()` to read `data/projects/*.md` stems dynamically (no hardcoded list), then does simple substring match on the query.

**Think loop — `think_stream(user_query) → AsyncIterator[str]`**

This is the main path used by the CLI:

```
1. assemble_context(query)
2. Build messages: [system, user]
3. For up to 3 rounds:
   a. Open streaming request (llm.stream)
   b. Buffer first 200 chars
   c. Check buffer for "TOOL: <name>" pattern
   d. If tool found:
        - Drain rest of stream silently
        - Execute tool via execute_tool()
        - Append [assistant, tool_result] to messages
        - Loop
   e. If no tool:
        - Yield buffer immediately
        - Continue streaming remaining tokens
        - Record turn
        - Return
4. Record turn in current_session_turns
```

One LLM call for the common case (no tools). True token-by-token streaming to the terminal.

**Non-streaming path — `think(user_query) → str`**

Same logic without streaming. Used internally (e.g. for session summarization). Not called by the CLI directly.

**Session teardown — `close_session()`**

Called on exit. If turns exist:
1. Generates a 1-sentence summary via `llm.generate()`
2. Embeds the summary via `llm.embed()`
3. Saves to `sessions` vec0 table with project tags and raw turns
4. Closes `LLMClient`

Embed/save failures are swallowed — shutdown never crashes.

**Tool calling format (v1):**

The system prompt instructs the model to respond with:
```
TOOL: tool_name
ARGS: {"key": "value"}
```
Detection is regex-based. Robust enough for Qwen2.5 which follows format instructions reliably.

---

## Memory (`jarvis/memory/`)

### `memory/__init__.py` — Core

**DB path:** `data/memory.db`

**`init_db()`** — must be called explicitly from transport before any DB access. Creates:
- `data/notes/`
- `data/projects/`
- `data/memory.db` with three tables (below)

**`_connect() → sqlite3.Connection`** — opens a fresh connection with sqlite-vec loaded and `row_factory = sqlite3.Row`.

### Database Schema

**`sessions`** (vec0 virtual table)
```sql
CREATE VIRTUAL TABLE sessions USING vec0(
  id INTEGER PRIMARY KEY,
  summary TEXT,          -- 1-sentence LLM summary
  embedding FLOAT[384],  -- bge-small-en-v1.5 embedding of summary
  project_tags TEXT,     -- JSON array of project names mentioned
  raw_turns TEXT,        -- JSON array of {user, assistant, timestamp}
  timestamp TEXT         -- ISO 8601
)
```

**`corpus`** (vec0 virtual table)
```sql
CREATE VIRTUAL TABLE corpus USING vec0(
  id INTEGER PRIMARY KEY,
  content TEXT,          -- text chunk (512 chars)
  embedding FLOAT[384],
  source TEXT,           -- filename or URL
  chunk_index INTEGER,
  timestamp TEXT
)
```

**`projects`** (regular table)
```sql
CREATE TABLE projects (
  filename TEXT PRIMARY KEY,   -- e.g. "farm.md"
  last_updated TEXT
)
```

### Key Functions

| Function | Description |
|----------|-------------|
| `get_live_context() → str` | Reads `data/live_context.md` |
| `update_live_context(content)` | Writes `data/live_context.md` |
| `scan_projects() → list[str]` | Returns stems of all `.md` files in `data/projects/` |
| `load_project_file(name) → str\|None` | Reads `data/projects/<name>.md` |
| `update_project_file(name, content)` | Writes project file + updates `projects` table timestamp |
| `save_session(summary, embedding, tags, turns) → int` | Inserts into `sessions` vec0 |
| `search_sessions(query_vec, k, project_tag) → list[dict]` | KNN search; over-fetches k×3 then filters by project_tag in Python (vec0 limitation: cannot combine MATCH + WHERE on metadata in same query) |
| `save_corpus_chunk(content, embedding, source, chunk_index) → int` | Inserts single chunk into `corpus` |
| `search_corpus(query_vec, k) → list[dict]` | KNN search over corpus |

### `memory/session.py`

Thin re-export of `save_session` and `search_sessions` from `__init__`. Exists as a clean import target.

### `memory/corpus.py` — RAG Ingestion

```python
async def ingest(content: str, source: str, llm_client: LLMClient) -> int
```

Pipeline:
1. `_chunk(content)` — splits text into 512-char chunks with 64-char overlap
2. `llm_client.embed(chunks)` — batch embed all chunks
3. `save_corpus_chunk()` for each (chunk, embedding) pair
4. Returns count of chunks stored

```python
def _chunk(text: str) -> list[str]
```
Simple character-level sliding window. CHUNK_SIZE=512, OVERLAP=64.

---

## Tools (`jarvis/tools/__init__.py`)

All tools are native `async` Python functions. No registry decorators, no abstraction.

| Tool | Signature | Description |
|------|-----------|-------------|
| `shell` | `(command: str) → str` | `asyncio.create_subprocess_shell`, returns stdout or stderr with exit code |
| `note` | `(content: str, filename: str\|None) → str` | Saves to `data/notes/<timestamp>.md` |
| `stats` | `() → str` | CPU%, memory%, disk% via shell commands |
| `web` | `(url: str) → str` | httpx GET, truncates at 10,000 chars |
| `recall` | `(query: str) → str` | Stub — returns placeholder (vector search not yet wired to tools) |
| `session_recall` | `(query: str) → str` | Stub |

```python
TOOLS: dict[str, Callable] = { "shell": shell, "note": note, ... }

async def execute_tool(tool_name: str, **kwargs) -> str
```

Unknown tool names return an error string (no exception — the brain handles it gracefully).

---

## Transport v1 — CLI (`jarvis/transport/cli.py`)

### Startup sequence

```
main()
  init_db()
  CLITransport(Brain()).run()
```

### Input routing

```
raw input
  ├── empty string           → skip
  ├── "exit" / "quit" / "q"  → _shutdown() + break
  ├── starts with "/"        → _dispatch_command()
  └── everything else        → _stream_response()
```

### Slash commands

| Command | Handler | What it does |
|---------|---------|--------------|
| `/help` | `cmd_help` | Renders command table in a Rich panel |
| `/context` | `cmd_context` | Prints `live_context.md` in a panel |
| `/memory` | `cmd_memory` | Queries DB for session/corpus/project counts |
| `/projects` | `cmd_projects` | Lists `data/projects/*.md` stems with file sizes |
| `/ingest <path>` | `cmd_ingest` | Reads file → `corpus.ingest()` → reports chunk count |
| `/clear` | `cmd_clear` | Clears `brain.current_session_turns` (not DB) |
| `/exit` `/quit` | inline | `_shutdown()` + sets `running = False` |

### Streaming display — `_stream_response(user_input)`

```
print rule (dim blue)
print "JARVIS" header
async for token in brain.think_stream(user_input):
    sys.stdout.write(token)
    sys.stdout.flush()
print newline
print rule (dim blue)
```

Tokens go directly to `sys.stdout` to bypass Rich buffering. Rich is only used for structural elements (rules, panels, prompts).

### Shutdown — `_shutdown()`

Prints "Saving session...", calls `brain.close_session()`, prints "Goodbye."

---

## Data Flow: Single Query

```
You: "what's the status of the farm project?"

CLITransport._stream_response()
  └── Brain.think_stream("what's the status of the farm project?")
        └── assemble_context()
              ├── get_live_context()           → data/live_context.md
              ├── scan_projects()              → ["farm", ...]
              ├── load_project_file("farm")    → data/projects/farm.md (if exists)
              ├── llm.embed([query])           → [384-dim vector]
              ├── search_sessions(vec, k=3)    → [] (empty until sessions saved)
              └── search_corpus(vec, k=5)      → [] (empty until ingest run)
        → context assembled (Layer 1 + Layer 4 if farm.md exists)
        → messages = [system(context), user(query)]
        → llm.stream(messages)
              → buffer 200 chars
              → no TOOL: found
              → yield buffer + continue streaming
        → tokens stream to sys.stdout
        → turn recorded in current_session_turns

[on exit]
  Brain.close_session()
    → llm.generate([summarize turns])   → "User asked about farm project status"
    → llm.embed([summary])              → [384-dim vector]
    → save_session(summary, vec, ["farm"], turns)
    → llm.close()
```

---

## Data Flow: RAG Ingest

```
You: /ingest ~/notes/hydroponics_guide.md

cmd_ingest(brain, "~/notes/hydroponics_guide.md")
  → path.read_text()                     → raw text (~50,000 chars)
  → corpus.ingest(text, "hydroponics_guide.md", brain.llm)
        → _chunk(text)                   → ~100 chunks of 512 chars
        → brain.llm.embed(chunks)        → [[384 floats], ...]  (batch request)
        → save_corpus_chunk() × 100
  → "Stored 100 chunks from 'hydroponics_guide.md' in corpus."

[next query mentioning hydroponics]
  → assemble_context()
  → search_corpus(query_vec, k=5)        → top 5 relevant chunks
  → injected into prompt as "# Knowledge Base"
```

---

## Configuration

No config files. All defaults are in the code:

| Setting | Default | Location |
|---------|---------|----------|
| LLM base URL | `http://localhost:8080` | `LLMClient.__init__` |
| Embed URL | same as base URL | `LLMClient.__init__` |
| Generation timeout | 300s | `LLMClient._get_client` |
| Context window budget | 32,000 tokens | `Brain.__init__` |
| Tool detection buffer | 200 chars | `brain/__init__.py` |
| Max tool rounds | 3 | `Brain.think_stream` |
| Session turn budget | 4,000 chars | `Brain._compact_turns` |
| Corpus chunk size | 512 chars | `corpus.py` |
| Corpus overlap | 64 chars | `corpus.py` |
| Session KNN k | 3 | `Brain.assemble_context` |
| Corpus KNN k | 5 | `Brain.assemble_context` |

---

## Transport Roadmap

| Version | Transport | Status |
|---------|-----------|--------|
| v1 | CLI (`transport/cli.py`) | **Active** |
| v2 | Telegram bot | Planned |
| v3 | Voice (OpenWakeWord + Canary-180M + Kokoro TTS) | Future — code in `transport/voice/` |

Brain is fully transport-agnostic. Swapping transport = instantiate `Brain()`, call `brain.think_stream()`, call `brain.close_session()` on disconnect.

---

## Known Limitations (v1)

1. **Tool calling is regex-based.** Works reliably with Qwen2.5-32B which follows format instructions. Will need proper function-calling schema for smaller models.

2. **`recall` and `session_recall` tools are stubs.** The DB search functions exist and are wired into context assembly, but the tools don't yet call them. The LLM can't explicitly request a memory search mid-conversation.

3. **No `live_context.md` editing from JARVIS.** The agent can propose changes verbally but there's no `/context edit` or tool to write back to it.

4. **Single tool call per round.** The regex only extracts one TOOL:/ARGS: block. Parallel tool calls are not supported.

5. **Chunking is character-level.** No sentence or paragraph awareness. Works fine for most text; may split mid-sentence.

---

## Running

```bash
# Start llama.cpp server (Qwen2.5-32B-Instruct Q4_K_M)
./llama-server -m /path/to/model.gguf --port 8080 -ngl 99

# Start JARVIS
uv run jarvis
```

If the embedding server is separate (e.g. bge-small on port 8081):
```python
# Override in brain/__init__.py Brain.__init__:
self.llm = LLMClient(base_url="http://localhost:8080", embed_url="http://localhost:8081")
```
