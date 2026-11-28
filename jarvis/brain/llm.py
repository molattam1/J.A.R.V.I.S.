"""Provider contracts and OpenAI-compatible chat and embedding adapters."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from ..config import EmbeddingConfig, LLMConfig

Message = dict[str, Any]


@dataclass(frozen=True)
class Text:
    content: str


@dataclass(frozen=True)
class Reasoning:
    content: str


@dataclass(frozen=True)
class ToolCalls:
    calls: list[Message]


ChatEvent = Text | Reasoning | ToolCalls


class ChatProvider(Protocol):
    def stream(
        self,
        messages: list[Message],
        tools: Sequence[Message] = (),
        *,
        max_tokens: int | None = None,
    ) -> AsyncIterator[ChatEvent]: ...

    async def close(self) -> None: ...


@dataclass(frozen=True)
class Embeddings:
    index: str
    vectors: list[list[float]]


class EmbeddingProvider(Protocol):
    async def embed(self, texts: list[str]) -> Embeddings: ...

    async def close(self) -> None: ...


def api_url(base_url: str, route: str) -> str:
    root = base_url.rstrip("/")
    return f"{root}/{route}" if root.endswith("/v1") else f"{root}/v1/{route}"


def auth_headers(env: str) -> dict[str, str]:
    if not env:
        return {}
    key = os.getenv(env)
    if not key:
        raise ValueError(f"Set the {env} environment variable for the configured provider")
    return {"Authorization": f"Bearer {key}"}


class OpenAIChat:
    def __init__(self, cfg: LLMConfig, *, transport: httpx.AsyncBaseTransport | None = None):
        self.cfg = cfg
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(cfg.timeout, connect=min(cfg.timeout, 5.0)),
            transport=transport,
        )

    async def stream(
        self,
        messages: list[Message],
        tools: Sequence[Message] = (),
        *,
        max_tokens: int | None = None,
    ) -> AsyncIterator[ChatEvent]:
        body: Message = {
            "messages": messages,
            self.cfg.token_parameter: max_tokens or self.cfg.max_tokens,
            "stream": True,
        }
        if self.cfg.send_temperature:
            body["temperature"] = self.cfg.temperature
        if self.cfg.model:
            body["model"] = self.cfg.model
        if tools:
            body.update(tools=list(tools), tool_choice="auto")

        calls: dict[int, Message] = {}
        completed = False
        finish_reason = None
        async with self.client.stream(
            "POST",
            api_url(self.cfg.base_url, "chat/completions"),
            json=body,
            headers=auth_headers(self.cfg.api_key_env),
        ) as response:
            response.raise_for_status()
            if "application/json" in response.headers.get("content-type", ""):
                message = json.loads(await response.aread())["choices"][0]["message"]
                if content := message.get("content") or message.get("refusal"):
                    yield Text(content)
                if message.get("tool_calls"):
                    yield ToolCalls(message["tool_calls"])
                return

            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    completed = True
                    break
                chunk = json.loads(payload)
                if chunk.get("error"):
                    raise RuntimeError(f"Chat provider error: {chunk['error']}")
                for choice in chunk.get("choices", []):
                    if choice.get("index", 0) != 0:
                        continue
                    finish_reason = choice.get("finish_reason") or finish_reason
                    completed |= finish_reason is not None
                    delta = choice.get("delta", {})
                    if reasoning := delta.get("reasoning_content"):
                        yield Reasoning(reasoning)
                    if content := delta.get("content") or delta.get("refusal"):
                        yield Text(content)
                    for fragment in delta.get("tool_calls") or ():
                        index = fragment.get("index", 0)
                        call = calls.setdefault(
                            index,
                            {
                                "id": "",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        call["id"] += fragment.get("id") or ""
                        function = fragment.get("function") or {}
                        call["function"]["name"] += function.get("name") or ""
                        call["function"]["arguments"] += function.get("arguments") or ""

        if not completed:
            raise RuntimeError("Chat stream ended before a completion marker")
        if calls and finish_reason in {"length", "content_filter"}:
            raise RuntimeError("Chat provider interrupted a tool call")
        if calls:
            yield ToolCalls([calls[index] for index in sorted(calls)])

    async def close(self) -> None:
        await self.client.aclose()


class OpenAIEmbeddings:
    def __init__(
        self,
        cfg: EmbeddingConfig,
        *,
        model_identity: str = "",
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.cfg = cfg
        self.model_identity = model_identity
        self._model = cfg.model
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(cfg.timeout, connect=min(cfg.timeout, 5.0)),
            transport=transport,
        )

    async def embed(self, texts: list[str]) -> Embeddings:
        headers = auth_headers(self.cfg.api_key_env)
        if not self._model:
            response = await self.client.get(api_url(self.cfg.base_url, "models"), headers=headers)
            response.raise_for_status()
            models = response.json()["data"]
            if len(models) != 1 or not models[0].get("id"):
                raise ValueError(
                    "Set embeddings.model when the provider does not list exactly one model"
                )
            self._model = models[0]["id"]
        identity = self.model_identity or api_url(self.cfg.base_url, "") + self._model
        index = self.cfg.index or f"openai:{identity}"

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.cfg.batch_size):
            batch = texts[start : start + self.cfg.batch_size]
            response = await self.client.post(
                api_url(self.cfg.base_url, "embeddings"),
                headers=headers,
                json={"input": batch, "model": self._model, "encoding_format": "float"},
            )
            response.raise_for_status()
            try:
                items = sorted(response.json()["data"], key=lambda item: item["index"])
                if [item["index"] for item in items] != list(range(len(batch))):
                    raise ValueError("Embedding provider returned invalid batch indexes")
                for item in items:
                    vector = item["embedding"]
                    if (
                        not isinstance(vector, list)
                        or not vector
                        or any(
                            type(value) not in {int, float} or not math.isfinite(value)
                            for value in vector
                        )
                    ):
                        raise ValueError("Embedding provider must return finite float vectors")
                    vectors.append(vector)
            except (KeyError, TypeError) as exc:
                raise ValueError("Embedding provider returned an invalid response") from exc
        return Embeddings(index, vectors)

    async def close(self) -> None:
        await self.client.aclose()


class DemoChat:
    async def stream(
        self,
        messages: list[Message],
        tools: Sequence[Message] = (),
        *,
        max_tokens: int | None = None,
    ) -> AsyncIterator[ChatEvent]:
        last = messages[-1]
        if last["role"] == "tool":
            yield Text(f"Demo tool result: {last['content']}")
        elif last["content"] == "demo:clock" and any(
            tool["function"]["name"] == "get_datetime" for tool in tools
        ):
            yield ToolCalls(
                [
                    {
                        "id": "demo-clock",
                        "type": "function",
                        "function": {"name": "get_datetime", "arguments": "{}"},
                    }
                ]
            )
        elif len(messages) == 1:
            yield Text("Offline demo conversation.")
        else:
            yield Text("Offline demo received: ")
            yield Text(last["content"])

    async def close(self) -> None:
        pass


class DemoEmbeddings:
    def __init__(self, index: str = "") -> None:
        self.index = index or "demo:word-hash-v1"

    async def embed(self, texts: list[str]) -> Embeddings:
        vectors = []
        for text in texts:
            vector = [0.0] * 64
            for word in re.findall(r"\w+", text.casefold()):
                digest = hashlib.blake2s(word.encode(), digest_size=2).digest()
                vector[int.from_bytes(digest, "little") % len(vector)] += 1.0
            length = math.sqrt(sum(value * value for value in vector)) or 1.0
            vectors.append([value / length for value in vector])
        return Embeddings(self.index, vectors)

    async def close(self) -> None:
        pass
