"""
LLM client — talks to the llama.cpp OpenAI-compatible endpoint.
Model: Qwen2.5-32B-Instruct Q4_K_M
"""

import json
from typing import AsyncIterator

import httpx


class LLMClient:
    def __init__(
        self,
        base_url: str = "http://localhost:8080",
        embed_url: str | None = None,
    ) -> None:
        self.base_url  = base_url.rstrip("/")
        # embed_url defaults to same server; override if bge runs on a separate port
        self.embed_url = (embed_url or base_url).rstrip("/")
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=300.0)
        return self._client

    async def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> str:
        """Generate a response (blocking, returns full string)."""
        client = self._get_client()
        response = await client.post(
            f"{self.base_url}/v1/chat/completions",
            json={
                "messages":    messages,
                "temperature": temperature,
                "max_tokens":  max_tokens,
                "stream":      False,
            },
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"LLM API error {response.status_code}: {response.text}"
            )
        return response.json()["choices"][0]["message"]["content"]

    async def stream(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> AsyncIterator[str]:
        """
        Stream response tokens via SSE.
        Yields str chunks as they arrive from the server.
        """
        client = self._get_client()
        async with client.stream(
            "POST",
            f"{self.base_url}/v1/chat/completions",
            json={
                "messages":    messages,
                "temperature": temperature,
                "max_tokens":  max_tokens,
                "stream":      True,
            },
        ) as response:
            if response.status_code != 200:
                raise RuntimeError(f"LLM API error {response.status_code}")
            async for line in response.aiter_lines():
                if not line.startswith("data: "):
                    continue
                payload = line[6:]
                if payload.strip() == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                    delta = chunk["choices"][0]["delta"].get("content", "")
                    if delta:
                        yield delta
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """
        Batch embed texts.
        llama.cpp /v1/embeddings accepts {"input": ["text1", "text2", ...]}.
        """
        client = self._get_client()
        response = await client.post(
            f"{self.embed_url}/v1/embeddings",
            json={"input": texts},
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"Embedding API error {response.status_code}: {response.text}"
            )
        data = response.json()["data"]
        return [item["embedding"] for item in sorted(data, key=lambda x: x["index"])]

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
