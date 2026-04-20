"""
Brain — context assembly + LLM + tool execution.
One context window, one loop. No multi-agent, no planner/executor split.
"""

import json
import re
from datetime import datetime
from typing import AsyncIterator

from ..memory import (
    get_live_context,
    load_project_file,
    save_session,
    scan_projects,
    search_corpus,
    search_sessions,
)
from ..tools import execute_tool
from .llm import LLMClient

_TOOL_RE = re.compile(r"TOOL:\s*(\w+)", re.IGNORECASE)
_ARGS_RE = re.compile(r"ARGS:\s*(\{.*?\})", re.DOTALL)

# Buffer enough chars to catch "TOOL: name\nARGS: {...}" at the top of a response
_TOOL_DETECT_BUFFER = 200

_SYSTEM_PROMPT_TEMPLATE = """\
You are JARVIS, a personal AI assistant for Omar.

{context}

To use a tool, respond with exactly:
TOOL: tool_name
ARGS: {{"key": "value"}}

Available tools: shell, note, stats, web, recall, session_recall

For normal responses, just reply directly.\
"""


class Brain:
    def __init__(self) -> None:
        self.llm = LLMClient()
        self.current_session_turns: list[dict] = []

    # ------------------------------------------------------------------
    # Context assembly
    # ------------------------------------------------------------------

    async def assemble_context(self, user_query: str) -> str:
        parts: list[str] = []

        # Layer 1: live context — always included
        live = get_live_context()
        if live:
            parts.append(f"# Live Context\n{live}\n")

        # Layer 4: project files — loaded whole on keyword match
        for proj in self._extract_project_names(user_query):
            content = load_project_file(proj)
            if content:
                parts.append(f"# Project: {proj}\n{content}\n")

        # Layers 2 & 3: vector search — silently skip if embed server is down
        try:
            vecs = await self.llm.embed([user_query])
            qvec = vecs[0]

            sessions = search_sessions(qvec, k=3)
            if sessions:
                block = "\n".join(
                    f"- [{r['timestamp'][:10]}] {r['summary']}" for r in sessions
                )
                parts.append(f"# Relevant Past Sessions\n{block}\n")

            hits = search_corpus(qvec, k=5)
            if hits:
                block = "\n".join(
                    f"[{r['source']}] {r['content'][:300]}" for r in hits
                )
                parts.append(f"# Knowledge Base\n{block}\n")
        except Exception:
            pass  # embedding server not running — Layers 2/3 degrade gracefully

        # In-session turns (most recent, within ~4k char budget)
        if self.current_session_turns:
            parts.append(f"# Session So Far\n{self._compact_turns(4000)}\n")

        return "\n".join(parts)

    def _extract_project_names(self, query: str) -> list[str]:
        known = scan_projects()
        q = query.lower()
        return [p for p in known if p in q]

    def _compact_turns(self, char_budget: int) -> str:
        lines: list[str] = []
        used = 0
        for turn in reversed(self.current_session_turns):
            block = f"User: {turn['user']}\nAssistant: {turn['assistant']}\n"
            if used + len(block) > char_budget:
                skipped = len(self.current_session_turns) - len(lines)
                if skipped:
                    lines.insert(0, f"[{skipped} earlier turn(s) omitted]\n")
                break
            lines.insert(0, block)
            used += len(block)
        return "".join(lines)

    # ------------------------------------------------------------------
    # Build prompt
    # ------------------------------------------------------------------

    def _build_messages(self, user_query: str, context: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": _SYSTEM_PROMPT_TEMPLATE.format(context=context)},
            {"role": "user",   "content": user_query},
        ]

    # ------------------------------------------------------------------
    # Tool execution (shared by both think paths)
    # ------------------------------------------------------------------

    async def _run_tool(self, response_text: str) -> str | None:
        """
        If response_text contains a TOOL: call, execute it and return the result.
        Returns None if no tool call found.
        """
        tool_match = _TOOL_RE.search(response_text)
        if not tool_match:
            return None
        tool_name = tool_match.group(1)
        args: dict = {}
        args_match = _ARGS_RE.search(response_text)
        if args_match:
            try:
                args = json.loads(args_match.group(1))
            except json.JSONDecodeError:
                pass
        return await execute_tool(tool_name, **args)

    def _record_turn(self, user_query: str, assistant_response: str) -> None:
        self.current_session_turns.append(
            {
                "user":      user_query,
                "assistant": assistant_response,
                "timestamp": datetime.now().isoformat(),
            }
        )

    # ------------------------------------------------------------------
    # think() — non-streaming (kept for internal use / testing)
    # ------------------------------------------------------------------

    async def think(self, user_query: str) -> str:
        context  = await self.assemble_context(user_query)
        messages = self._build_messages(user_query, context)
        response = ""

        for _ in range(3):
            response    = await self.llm.generate(messages)
            tool_result = await self._run_tool(response)
            if tool_result is None:
                break
            messages.append({"role": "assistant", "content": response})
            messages.append({"role": "user",      "content": f"Tool result:\n{tool_result}"})

        self._record_turn(user_query, response)
        return response

    # ------------------------------------------------------------------
    # think_stream() — true streaming with buffered tool detection
    # ------------------------------------------------------------------

    async def think_stream(self, user_query: str) -> AsyncIterator[str]:
        """
        Stream the final response token-by-token.

        Tool-call rounds are handled silently: the first _TOOL_DETECT_BUFFER chars
        of each stream are buffered to check for a TOOL: header. If found, the rest
        of the stream is drained, the tool is executed, and a new stream starts.
        If no tool is found in the buffer, the buffer is yielded and streaming
        continues normally — one LLM call total for the common case.
        """
        context  = await self.assemble_context(user_query)
        messages = self._build_messages(user_query, context)

        for _ in range(3):
            gen    = self.llm.stream(messages)
            buffer = ""

            # Fill detection buffer
            async for token in gen:
                buffer += token
                if len(buffer) >= _TOOL_DETECT_BUFFER:
                    break

            tool_match = _TOOL_RE.search(buffer)
            if tool_match:
                # Drain the rest silently to complete the tool call text
                async for token in gen:
                    buffer += token

                tool_result = await self._run_tool(buffer)
                messages.append({"role": "assistant", "content": buffer})
                messages.append({"role": "user",      "content": f"Tool result:\n{tool_result}"})
                continue

            # No tool — yield buffer then stream the rest
            full_response = buffer
            yield buffer
            async for token in gen:
                full_response += token
                yield token

            self._record_turn(user_query, full_response)
            return

        # Exhausted tool rounds — yield final buffer as-is
        yield buffer
        self._record_turn(user_query, buffer)

    # ------------------------------------------------------------------
    # Session teardown
    # ------------------------------------------------------------------

    async def close_session(self) -> None:
        if self.current_session_turns:
            await self._persist_session()
        await self.llm.close()

    async def _persist_session(self) -> None:
        turns      = self.current_session_turns
        turns_text = "\n".join(
            f"User: {t['user']}\nAssistant: {t['assistant'][:200]}" for t in turns
        )

        try:
            summary = await self.llm.generate(
                [{"role": "user", "content": f"Summarize this conversation in one sentence:\n{turns_text}"}],
                max_tokens=100,
            )
        except Exception:
            summary = f"Session — {len(turns)} turn(s)"

        try:
            vecs = await self.llm.embed([summary])
            tags = list(
                {p for t in turns for p in self._extract_project_names(t["user"])}
            )
            save_session(summary, vecs[0], tags, turns)
        except Exception:
            pass  # don't crash on shutdown if embed server is unavailable
