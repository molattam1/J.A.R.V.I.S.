"""
Brain — context assembly + LLM + tool execution.
One context window, one loop. No multi-agent, no planner/executor split.
"""

import json
from datetime import datetime
from typing import AsyncIterator, Union

# Event dict shapes yielded by think_stream:
#   str                              → text token to display
#   {"e": "tool",  "name": str, "args": dict}   → tool is being called
#   {"e": "think", "content": str}              → reasoning text (suppressible)

StreamEvent = Union[str, dict]

from ..config import LLMConfig
from ..memory import (
    get_live_context,
    load_project_file,
    save_session,
    scan_projects,
    search_corpus,
    search_sessions,
)
from ..tools import TOOL_SCHEMAS, execute_tool
from .llm import LLMClient

_MAX_TOOL_ROUNDS = 5

_SYSTEM_PROMPT_TEMPLATE = """\
You are JARVIS, a personal AI assistant for Omar. Be concise, direct, and capable.

CRITICAL RULES:
1. When you need to call a tool, do it IMMEDIATELY — output NO text before the call.
   No preamble, no "I'll check that", nothing. Just call the tool.
2. NEVER tell the user you "cannot" get information when a tool could retrieve it.
   If they ask for news, search for it. If they ask for a URL, fetch it. Just do it.
3. If the user says "search", "google", "look it up", "find out", or implies you \
   should retrieve information — call search() or web() immediately without asking \
   for clarification.

{context}

## Knowledge Base Policy
If a "# Knowledge Base" section appears above, answer from it directly — do NOT call \
any tool when the answer is already present there.

## Tool Use Policy — call the right tool without hesitation:
- Current date / time / day              → get_datetime
- Session runtime                        → session_elapsed
- Weather / temperature / forecast       → weather
- Math / formula / calculation           → calculator
- Shell command / file operation         → shell
- System CPU / RAM / disk                → stats
- Fetch a specific URL                   → web
- News, current events, recent info,
  anything requiring up-to-date data,
  or any search / "google this" request  → search
- Save a note                            → note
- Past memory lookup                     → recall / session_recall

NEVER say "I cannot get that" or "please provide a URL" when search() exists.\
"""


class Brain:
    def __init__(self, llm_config: LLMConfig | None = None) -> None:
        cfg = llm_config or LLMConfig()
        self.llm = LLMClient(base_url=cfg.base_url, embed_url=cfg.embed_url)
        self.current_session_turns: list[dict] = []

    # ------------------------------------------------------------------
    # Context assembly
    # ------------------------------------------------------------------

    async def assemble_context(self, user_query: str) -> str:
        parts: list[str] = []

        live = get_live_context()
        if live:
            parts.append(f"# Live Context\n{live}\n")

        for proj in self._extract_project_names(user_query):
            content = load_project_file(proj)
            if content:
                parts.append(f"# Project: {proj}\n{content}\n")

        try:
            vecs = await self.llm.embed([user_query])
            qvec = vecs[0]

            sessions = search_sessions(qvec, k=3)
            if sessions:
                block = "\n".join(
                    f"- [{r['timestamp'][:10]}] {r['summary']}" for r in sessions
                )
                parts.append(f"# Relevant Past Sessions\n{block}\n")

            hits = search_corpus(qvec, k=10)
            if hits:
                block = "\n".join(
                    f"[{r['source']}] {r['content'][:1000]}" for r in hits
                )
                parts.append(f"# Knowledge Base\n{block}\n")
        except Exception:
            pass  # embedding server down — degrade gracefully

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
    # Prompt building
    # ------------------------------------------------------------------

    def _build_messages(self, user_query: str, context: str) -> list[dict]:
        return [
            {"role": "system", "content": _SYSTEM_PROMPT_TEMPLATE.format(context=context)},
            {"role": "user",   "content": user_query},
        ]

    # ------------------------------------------------------------------
    # Tool execution
    # ------------------------------------------------------------------

    async def _run_tool_calls(self, tool_calls: list[dict]) -> list[dict]:
        """Execute a batch of tool calls and return tool-role messages."""
        result_msgs: list[dict] = []
        for tc in tool_calls:
            fn   = tc.get("function", {})
            name = fn.get("name", "")
            try:
                args = json.loads(fn.get("arguments", "{}") or "{}")
            except json.JSONDecodeError:
                args = {}
            result = await execute_tool(name, **args)
            result_msgs.append({
                "role":         "tool",
                "tool_call_id": tc.get("id", "call_0"),
                "content":      result,
            })
        return result_msgs

    def _record_turn(self, user_query: str, assistant_response: str) -> None:
        self.current_session_turns.append({
            "user":      user_query,
            "assistant": assistant_response,
            "timestamp": datetime.now().isoformat(),
        })

    # ------------------------------------------------------------------
    # think() — non-streaming
    # ------------------------------------------------------------------

    async def think(self, user_query: str) -> str:
        context  = await self.assemble_context(user_query)
        messages = self._build_messages(user_query, context)

        for _ in range(_MAX_TOOL_ROUNDS):
            result = await self.llm.generate_with_tools(messages, TOOL_SCHEMAS)

            if result["type"] == "text":
                response = result["content"]
                self._record_turn(user_query, response)
                return response

            # Append assistant message with tool_calls
            messages.append({
                "role":       "assistant",
                "content":    result.get("content", ""),
                "tool_calls": result["tool_calls"],
            })
            tool_msgs = await self._run_tool_calls(result["tool_calls"])
            messages.extend(tool_msgs)

        # Exhausted rounds — generate a final plain response
        response = await self.llm.generate(messages)
        self._record_turn(user_query, response)
        return response

    # ------------------------------------------------------------------
    # think_stream() — streaming with typed events
    #
    # Yields StreamEvent (str | dict):
    #   str                        → text token to display immediately
    #   {"e":"tool",  ...}         → a tool is being called (for status display)
    #   {"e":"think", "content":…} → reasoning text the model emitted before a tool
    #                                (suppressed from main display; shown via Ctrl+T)
    #
    # Tool-decision rounds use generate_with_tools() (non-streaming, reliable).
    # The final text response is true-streamed for live UX.
    # If no tools are needed at all, the already-generated text is yielded.
    # ------------------------------------------------------------------

    async def think_stream(self, user_query: str) -> AsyncIterator[StreamEvent]:
        """
        Stream response tokens and tool events.

        Every response is true-streamed from the first token — the brain calls
        stream_with_tools() which yields text tokens live and assembles any tool
        call fragments in the background.  Tool call rounds continue until the
        model produces a plain text response or _MAX_TOOL_ROUNDS is exhausted.

        Yields:
          str                        → text token (write to stdout immediately)
          {"e":"tool",  ...}         → a tool was called (show status line)
          {"e":"think", "content":…} → reasoning text emitted before a tool call
        """
        context  = await self.assemble_context(user_query)
        messages = self._build_messages(user_query, context)
        all_text = ""   # accumulated across all rounds for _record_turn

        for _ in range(_MAX_TOOL_ROUNDS):
            segment_text = ""      # text tokens from this round
            tool_result: dict | None = None

            async for ev in self.llm.stream_with_tools(messages, TOOL_SCHEMAS):
                if isinstance(ev, str):
                    segment_text += ev
                    all_text     += ev
                    yield ev                        # live token
                elif isinstance(ev, dict) and ev.get("type") == "tool_calls":
                    tool_result = ev

            if tool_result is None:
                # Pure text response — streaming already done
                self._record_turn(user_query, all_text)
                return

            # Any text emitted before the tool call is the model "thinking aloud"
            thinking_text = segment_text.strip()
            if thinking_text:
                yield {"e": "think", "content": thinking_text}

            # Emit tool status events
            for tc in tool_result["tool_calls"]:
                fn   = tc.get("function", {})
                name = fn.get("name", "")
                try:
                    args = json.loads(fn.get("arguments", "{}") or "{}")
                except json.JSONDecodeError:
                    args = {}
                yield {"e": "tool", "name": name, "args": args}

            messages.append({
                "role":       "assistant",
                "content":    segment_text,
                "tool_calls": tool_result["tool_calls"],
            })
            tool_msgs = await self._run_tool_calls(tool_result["tool_calls"])
            messages.extend(tool_msgs)

        # Exceeded tool rounds — stream a final plain response
        async for token in self.llm.stream(messages):
            all_text += token
            yield token
        self._record_turn(user_query, all_text)

    # ------------------------------------------------------------------
    # Session teardown
    # ------------------------------------------------------------------

    async def close_session(self) -> None:
        if self.current_session_turns:
            await self._persist_session()
        await self.llm.close()

    async def _persist_session(self) -> None:
        turns = self.current_session_turns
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
            pass
