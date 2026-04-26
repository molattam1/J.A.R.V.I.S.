# Graph Report - .  (2026-04-26)

## Corpus Check
- Corpus is ~11,431 words - fits in a single context window. You may not need a graph.

## Summary
- 232 nodes · 380 edges · 12 communities detected
- Extraction: 86% EXTRACTED · 13% INFERRED · 1% AMBIGUOUS · INFERRED: 51 edges (avg confidence: 0.79)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- [[_COMMUNITY_Tool Execution Layer|Tool Execution Layer]]
- [[_COMMUNITY_Brain & Context Assembly|Brain & Context Assembly]]
- [[_COMMUNITY_CLI Transport & Dispatch|CLI Transport & Dispatch]]
- [[_COMMUNITY_Memory & Corpus Ingestion|Memory & Corpus Ingestion]]
- [[_COMMUNITY_LLM Client & Brain Core|LLM Client & Brain Core]]
- [[_COMMUNITY_Session Memory & Tools|Session Memory & Tools]]
- [[_COMMUNITY_Wake Word Detection|Wake Word Detection]]
- [[_COMMUNITY_Audio Transcription|Audio Transcription]]
- [[_COMMUNITY_Audio Normalization|Audio Normalization]]
- [[_COMMUNITY_Voice Activity Detection|Voice Activity Detection]]
- [[_COMMUNITY_Hardware Profile|Hardware Profile]]
- [[_COMMUNITY_Third-Party Tools|Third-Party Tools]]

## God Nodes (most connected - your core abstractions)
1. `Brain` - 15 edges
2. `LLMClient` - 13 edges
3. `JARVIS Personal AI Assistant` - 10 edges
4. `_connect()` - 9 edges
5. `CLITransport` - 9 edges
6. `Brain Class (brain/__init__.py)` - 8 edges
7. `memory/__init__.py Core Memory Module` - 8 edges
8. `Tools — Python functions for JARVIS capabilities. Native Python for internal; MC` - 7 edges
9. `ingest()` - 7 edges
10. `_extract_page_text()` - 7 edges

## Surprising Connections (you probably didn't know these)
- `Anti-Overengineering Directive` --semantically_similar_to--> `JARVIS Design Principles`  [INFERRED] [semantically similar]
  data/live_context.md → README.md
- `Rationale: No abstraction frameworks for tools` --semantically_similar_to--> `Anti-Overengineering Directive`  [INFERRED] [semantically similar]
  docs/architecture.md → data/live_context.md
- `JARVIS Personal AI Assistant` --references--> `Graphify Knowledge Graph (graphify-out/)`  [EXTRACTED]
  README.md → CLAUDE.md
- `Memory Layer 1: Live Context` --references--> `JARVIS Live System Prompt`  [INFERRED]
  README.md → data/live_context.md
- `Memory Layer 2: Session Memory (sqlite-vec)` --implements--> `sessions vec0 Virtual Table`  [INFERRED]
  README.md → docs/architecture.md

## Hyperedges (group relationships)
- **4-Layer Memory System** — arch_sessions_table, arch_corpus_table, arch_projects_table, readme_memory_layer1 [EXTRACTED 1.00]
- **RAG Ingestion Flow** — arch_memory_corpus, arch_chunk_function, arch_corpus_table [EXTRACTED 1.00]
- **Voice Pipeline v3 Components** — arch_voice_transport, perf_canary_180m, perf_kokoro_tts [INFERRED 0.80]

## Communities

### Community 0 - "Tool Execution Layer"
Cohesion: 0.07
Nodes (46): _ast_eval(), calculator(), _ddg_results(), execute_tool(), _extract_page_text(), _fetch_rss(), get_datetime(), _is_generic_news_query() (+38 more)

### Community 1 - "Brain & Context Assembly"
Cohesion: 0.06
Nodes (43): Brain.assemble_context() Context Assembly, Brain Class (brain/__init__.py), _chunk() Character-Level Sliding Window, transport/cli.py CLITransport, Brain.close_session() Session Teardown, corpus vec0 Virtual Table, RAG Ingest Pipeline, LLMClient (brain/llm.py) (+35 more)

### Community 2 - "CLI Transport & Dispatch"
Cohesion: 0.11
Nodes (26): _check_service(), CLITransport, cmd_clear(), cmd_context(), cmd_corpus(), cmd_export(), cmd_forget(), cmd_help() (+18 more)

### Community 3 - "Memory & Corpus Ingestion"
Cohesion: 0.12
Nodes (22): _chunk(), ingest(), Layer 3 — Knowledge corpus. PDFs, textbooks, scraped articles, code snippets — c, Chunk text, embed each chunk, insert into corpus.     llm_client: LLMClient inst, _connect(), get_live_context(), init_db(), load_project_file() (+14 more)

### Community 4 - "LLM Client & Brain Core"
Cohesion: 0.14
Nodes (9): Brain, Tools — Python functions for JARVIS capabilities. Native Python for internal; MC, Execute a batch of tool calls and return tool-role messages., LLMClient, LLM client — talks to the llama.cpp OpenAI-compatible endpoint. Embeddings: nomi, Batch embed texts.         llama.cpp /v1/embeddings accepts {"input": ["text1",, Generate a response (blocking, returns full string)., Stream response tokens via SSE.         Yields str chunks as they arrive from th (+1 more)

### Community 5 - "Session Memory & Tools"
Cohesion: 0.18
Nodes (11): execute_tool() Dispatcher, memory/session.py Re-export Module, note Tool, Rationale: One context window, one loop design, session_recall Tool (Stub), shell Tool, stats Tool, Brain.think_stream() Streaming Think Loop (+3 more)

### Community 6 - "Wake Word Detection"
Cohesion: 0.67
Nodes (2): listen_for_wake_word(), play_sound()

### Community 7 - "Audio Transcription"
Cohesion: 0.83
Nodes (2): clean_text(), transcribe_and_print()

### Community 8 - "Audio Normalization"
Cohesion: 0.67
Nodes (1): normalize_audio()

### Community 9 - "Voice Activity Detection"
Cohesion: 0.67
Nodes (1): record_via_vad()

### Community 26 - "Hardware Profile"
Cohesion: 1.0
Nodes (1): Ryzen 9 9950X CPU

### Community 27 - "Third-Party Tools"
Cohesion: 1.0
Nodes (1): Obsidian (Third-party Tool)

## Ambiguous Edges - Review These
- `memory/__init__.py Core Memory Module` → `recall Tool (Stub)`  [AMBIGUOUS]
  docs/architecture.md · relation: references
- `memory/session.py Re-export Module` → `session_recall Tool (Stub)`  [AMBIGUOUS]
  docs/architecture.md · relation: references

## Knowledge Gaps
- **56 isolated node(s):** `Main entry point - starts CLI transport.`, `Generate a response (blocking, returns full string).`, `Stream response tokens via SSE.         Yields str chunks as they arrive from th`, `Generate a response with OpenAI-compatible function calling.          Returns on`, `Batch embed texts.         llama.cpp /v1/embeddings accepts {"input": ["text1",` (+51 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **Thin community `Wake Word Detection`** (4 nodes): `wakeword.py`, `wakeword.py`, `listen_for_wake_word()`, `play_sound()`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Audio Transcription`** (4 nodes): `transcription.py`, `clean_text()`, `transcribe_and_print()`, `transcription.py`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Audio Normalization`** (3 nodes): `normalizer.py`, `normalize_audio()`, `normalizer.py`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Voice Activity Detection`** (3 nodes): `vad.py`, `vad.py`, `record_via_vad()`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Hardware Profile`** (1 nodes): `Ryzen 9 9950X CPU`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Third-Party Tools`** (1 nodes): `Obsidian (Third-party Tool)`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **What is the exact relationship between `memory/__init__.py Core Memory Module` and `recall Tool (Stub)`?**
  _Edge tagged AMBIGUOUS (relation: references) - confidence is low._
- **What is the exact relationship between `memory/session.py Re-export Module` and `session_recall Tool (Stub)`?**
  _Edge tagged AMBIGUOUS (relation: references) - confidence is low._
- **Why does `Tools — Python functions for JARVIS capabilities. Native Python for internal; MC` connect `LLM Client & Brain Core` to `Tool Execution Layer`, `Memory & Corpus Ingestion`?**
  _High betweenness centrality (0.162) - this node is a cross-community bridge._
- **Why does `LLMClient` connect `LLM Client & Brain Core` to `Memory & Corpus Ingestion`?**
  _High betweenness centrality (0.088) - this node is a cross-community bridge._
- **Why does `Brain` connect `LLM Client & Brain Core` to `CLI Transport & Dispatch`?**
  _High betweenness centrality (0.063) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `Brain` (e.g. with `LLMClient` and `main()`) actually correct?**
  _`Brain` has 2 INFERRED edges - model-reasoned connections that need verification._
- **Are the 4 inferred relationships involving `LLMClient` (e.g. with `Brain` and `Tools — Python functions for JARVIS capabilities. Native Python for internal; MC`) actually correct?**
  _`LLMClient` has 4 INFERRED edges - model-reasoned connections that need verification._