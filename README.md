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

2. **Set up llama.cpp server:**
   - Download Qwen2.5-32B-Instruct Q4_K_M
   - Start llama.cpp server on localhost:8080
   ```bash
   ./llama-server -m models/Qwen2.5-32B-Instruct-Q4_K_M.gguf --port 8080
   ```

3. **Run JARVIS:**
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

## Usage

JARVIS responds to natural language queries and can use tools when needed:

```
You: Check system stats
JARVIS: [Uses stats tool]
System Stats:
CPU Usage: 15.2%
Memory Usage: 45.8%
Disk Usage: 67.3%

You: Save this note about the farm project
JARVIS: [Uses note tool]
Note saved to /home/omar/jarvis_notes/note_20241220_143022.md
```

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
