"""
Managed server launcher — spins up llama-server processes for LLM + embeddings.
Only used when config.llm.mode == "managed".
"""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path

import httpx

from .config import ManagedConfig

_BINARY_CANDIDATES = [
    "build/bin/llama-server",
    "build/llama-server",
    "llama-server",
]

_READY_TIMEOUT = 120.0   # seconds to wait for each server to come up
_POLL_INTERVAL = 0.75


class ServerManager:
    def __init__(self, cfg: ManagedConfig) -> None:
        self.cfg = cfg
        self._procs: list[subprocess.Popen[bytes]] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def start(self) -> None:
        binary = self._find_binary()

        llm_proc = self._launch(binary, [
            "-m", self.cfg.llm_model,
            "--port", str(self.cfg.llm_port),
            "--ctx-size", str(self.cfg.llm_ctx),
            "--n-gpu-layers", str(self.cfg.llm_gpu_layers),
            "--host", "127.0.0.1",
        ])
        embed_proc = self._launch(binary, [
            "-m", self.cfg.embed_model,
            "--port", str(self.cfg.embed_port),
            "--ctx-size", str(self.cfg.embed_ctx),
            "--n-gpu-layers", str(self.cfg.embed_gpu_layers),
            "--host", "127.0.0.1",
            "--embeddings",
        ])

        self._procs = [llm_proc, embed_proc]

        await asyncio.gather(
            self._wait_ready(f"http://127.0.0.1:{self.cfg.llm_port}/health",   "LLM"),
            self._wait_ready(f"http://127.0.0.1:{self.cfg.embed_port}/health", "embed"),
        )

    def stop(self) -> None:
        for proc in self._procs:
            proc.terminate()
        self._procs.clear()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _find_binary(self) -> Path:
        base = Path(self.cfg.llama_cpp_path).expanduser()
        if not base.is_dir():
            raise FileNotFoundError(f"llama_cpp_path does not exist: {base}")
        for rel in _BINARY_CANDIDATES:
            candidate = base / rel
            if candidate.exists():
                return candidate
        raise FileNotFoundError(
            f"llama-server binary not found under {base}. "
            f"Tried: {', '.join(_BINARY_CANDIDATES)}"
        )

    def _launch(self, binary: Path, extra_args: list[str]) -> subprocess.Popen[bytes]:
        cmd = [str(binary), *extra_args]
        return subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    async def _wait_ready(self, url: str, label: str) -> None:
        deadline = asyncio.get_event_loop().time() + _READY_TIMEOUT
        async with httpx.AsyncClient(timeout=3.0) as client:
            while asyncio.get_event_loop().time() < deadline:
                # Bail early if the process died
                for proc in self._procs:
                    if proc.poll() is not None:
                        raise RuntimeError(
                            f"{label} server process exited with code {proc.returncode}"
                        )
                try:
                    r = await client.get(url)
                    if r.status_code < 500:
                        return
                except Exception:
                    pass
                await asyncio.sleep(_POLL_INTERVAL)

        raise TimeoutError(
            f"{label} server at {url} did not become ready within {_READY_TIMEOUT}s"
        )
