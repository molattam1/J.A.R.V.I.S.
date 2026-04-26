"""
LLM client — talks to the llama.cpp OpenAI-compatible endpoint.
Embeddings: nomic-embed-text-v1.5 (768-dim, 8192 token context) on separate port.
"""

import json
from typing import Any, AsyncIterator, Union

import httpx


class LLMClient:
    def __init__(
        self,
        base_url: str = "http://localhost:8080",
        embed_url: str = "http://localhost:8081",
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

    async def generate_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> dict[str, Any]:
        """
        Generate a response with OpenAI-compatible function calling.

        Returns one of:
          {"type": "text",       "content": str}
          {"type": "tool_calls", "content": str, "tool_calls": list[dict]}

        Falls back to plain generate() if the server rejects the tools parameter.
        """
        client = self._get_client()
        try:
            response = await client.post(
                f"{self.base_url}/v1/chat/completions",
                json={
                    "messages":    messages,
                    "tools":       tools,
                    "tool_choice": "auto",
                    "temperature": temperature,
                    "max_tokens":  max_tokens,
                    "stream":      False,
                },
            )
            if response.status_code != 200:
                raise RuntimeError(f"LLM API error {response.status_code}: {response.text}")

            choice  = response.json()["choices"][0]
            message = choice["message"]
            content = message.get("content") or ""
            tc_list = message.get("tool_calls")

            if tc_list:
                return {"type": "tool_calls", "content": content, "tool_calls": tc_list}
            return {"type": "text", "content": content}

        except RuntimeError:
            raise
        except Exception:
            # Server doesn't support tools — fall back to plain generation
            plain = await self.generate(messages, temperature=temperature, max_tokens=max_tokens)
            return {"type": "text", "content": plain}

    async def stream_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> AsyncIterator[Union[str, dict]]:
        """
        Stream a response that may include tool calls.

        Yields:
          str                                            → live text token
          {"type":"tool_calls","content":str,            → tool call batch
           "tool_calls":[...]}                             (assembled from fragments)

        Falls back to generate_with_tools() (non-streaming) if the server
        rejects the streaming+tools combination.
        """
        client = self._get_client()
        try:
            async with client.stream(
                "POST",
                f"{self.base_url}/v1/chat/completions",
                json={
                    "messages":    messages,
                    "tools":       tools,
                    "tool_choice": "auto",
                    "temperature": temperature,
                    "max_tokens":  max_tokens,
                    "stream":      True,
                },
            ) as response:
                if response.status_code != 200:
                    raise RuntimeError(f"LLM API error {response.status_code}")

                tc_buf: dict[int, dict] = {}   # index → assembled tool-call dict
                content_buf = ""               # text emitted alongside tool calls

                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    payload = line[6:]
                    if payload.strip() == "[DONE]":
                        break
                    try:
                        chunk  = json.loads(payload)
                        choice = chunk["choices"][0]
                        delta  = choice.get("delta", {})
                        reason = choice.get("finish_reason")

                        # Text token
                        text = delta.get("content") or ""
                        if text:
                            content_buf += text
                            yield text

                        # Tool-call fragments — assemble by index
                        for tc_delta in delta.get("tool_calls", []):
                            idx = tc_delta.get("index", 0)
                            if idx not in tc_buf:
                                tc_buf[idx] = {
                                    "id":       "",
                                    "type":     "function",
                                    "function": {"name": "", "arguments": ""},
                                }
                            buf = tc_buf[idx]
                            buf["id"] += tc_delta.get("id", "")
                            fn = tc_delta.get("function", {})
                            buf["function"]["name"]      += fn.get("name", "")
                            buf["function"]["arguments"] += fn.get("arguments", "")

                        if reason == "tool_calls" and tc_buf:
                            tcs = [tc_buf[i] for i in sorted(tc_buf)]
                            yield {"type": "tool_calls", "content": content_buf, "tool_calls": tcs}
                            return

                    except (json.JSONDecodeError, KeyError, IndexError):
                        continue

        except RuntimeError:
            raise
        except Exception:
            # Server rejected streaming+tools — fall back to non-streaming
            result = await self.generate_with_tools(messages, tools, temperature, max_tokens)
            if result["type"] == "text":
                yield result["content"]
            else:
                yield result  # type: ignore[misc]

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
