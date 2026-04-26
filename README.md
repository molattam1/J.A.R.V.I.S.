# J.A.R.V.I.S.

Just A Rather Very Intelligent System — Personal AI Assistant

## Overview

JARVIS is a personal AI assistant built from scratch following anti-bloat principles. It uses a 4-layer memory system and runs entirely locally with llama.cpp.

## Architecture

- **Transport Layer**: CLI (v1) → Telegram (v2) → Voice (v3)
- **Brain Layer**: Context assembly + LLM + tool execution
- **Memory Layers**: 
  - Layer 1: Live context (live_context.md)
  - Layer 2: Session memory (sqlite-vec)
  - Layer 3: Knowledge corpus (sqlite-vec) 
  - Layer 4: Project files (projects/*.md)

## Setup

1. **Install dependencies:**
   ```bash
   uv sync
   ```

2. **Set up LLM llama.cpp server:**
   - Download gemma-4-E4B-it-UD
   - Start llama.cpp server on localhost:8080
   ```bash
   ./llama-server -m models/gemma-4-E4B-it-UD.gguf --port 8080
   ```
2. **Set up embedding model llama.cpp server:**
   - Download nomic-embed-text-v1.5
   - Start llama.cpp server on localhost:8080
   ```bash
   ./llama-server -m models/nomic-embed-text-v1.5.Q4_K_M.gguf --embedding --port 8081 -b 2048 -c 8192 -ub 2048
   ```

4. **Run JARVIS:**
   ```bash
   uv run jarvis
   ```

## Current Status

✅ **Implemented:**
- Memory system with sqlite-vec
- LLM client for llama.cpp
- Tool system (shell, note, stats, web, recall, session_recall)
- Context assembly with compaction
- CLI transport with rich UI
- Live context and project file loading

🔄 **In Progress:**
- Vector search for sessions/corpus
- Session summarization and persistence
- Embedding generation

## Design Principles

- **One context window, one loop** — No multi-agent orchestration
- **Memory > reasoning** — Rich retrieval beats frontier models for personal use
- **Tools are Python functions** — No abstraction frameworks
- **Ship v1 that works** — Iterate after proving the concept

## Project Structure

```
jarvis/
├── brain/          # Context assembly + LLM calls
├── memory/         # 4-layer memory system
├── tools/          # Native Python tools
├── transport/      # CLI transport (v1)
└── main.py         # Entry point

data/
├── memory.db       # sqlite-vec database
├── live_context.md # Layer 1 memory
└── projects/       # Layer 4 memory
```
