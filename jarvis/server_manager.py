"""Lifecycle of the optional managed llama.cpp subprocesses."""

from __future__ import annotations

import asyncio
import shutil
import socket
from contextlib import AsyncExitStack, suppress
from pathlib import Path

import httpx

from .config import Config, active_chat, active_embeddings, managed_embeddings


class ServerManager:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._processes: list[asyncio.subprocess.Process] = []

    def _binary(self) -> str:
        setting = self.cfg.llm.managed.llama_cpp_path
        if not setting:
            if binary := shutil.which("llama-server"):
                return binary
            raise FileNotFoundError(
                "Install llama-server on PATH or set llm.managed.llama_cpp_path"
            )
        base = self.cfg.resolve(setting)
        if base.is_file():
            return str(base)
        for relative in ("build/bin", "build/bin/Release", "build", "."):
            for filename in ("llama-server", "llama-server.exe"):
                candidate = base / relative / filename
                if candidate.is_file():
                    return str(candidate)
        raise FileNotFoundError(f"Could not find llama-server under {base}")

    async def start(self) -> None:
        binary = self._binary()
        managed = self.cfg.llm.managed
        chat = active_chat(self.cfg)
        embeddings = active_embeddings(self.cfg)
        specs = []
        if chat.mode == "managed":
            specs.append(
                (
                    "chat",
                    chat.base_url,
                    chat.model,
                    managed.llm_model,
                    managed.llm_port,
                    managed.llm_ctx,
                    managed.llm_gpu_layers,
                    ["--jinja"] if chat.tools else [],
                )
            )
        if managed_embeddings(self.cfg):
            flags = ["--embeddings"]
            if managed.embed_pooling:
                flags.extend(["--pooling", managed.embed_pooling])
            specs.append(
                (
                    "embeddings",
                    embeddings.base_url,
                    embeddings.model,
                    managed.embed_model,
                    managed.embed_port,
                    managed.embed_ctx,
                    managed.embed_gpu_layers,
                    flags,
                )
            )
        for label, _, _, model, port, *_ in specs:
            if not model or not self.cfg.resolve(model).is_file():
                raise FileNotFoundError(f"Set the managed {label} model to an existing GGUF file")
            with socket.socket() as probe:
                probe.settimeout(0.2)
                if probe.connect_ex(("127.0.0.1", port)) == 0:
                    raise OSError(
                        f"Port {port} is already serving traffic. Select a different managed {label} port."
                    )

        log_dir = self.cfg.state_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        async with AsyncExitStack() as startup:
            startup.push_async_callback(self.stop)
            async with asyncio.TaskGroup() as tasks:
                for label, url, alias, model, port, context, layers, flags in specs:
                    path = self.cfg.resolve(model)
                    logfile = log_dir / f"llama-{label}.log"
                    with logfile.open("ab") as output:
                        proc = await asyncio.create_subprocess_exec(
                            binary,
                            "-m",
                            str(path),
                            "--alias",
                            alias,
                            "--host",
                            "127.0.0.1",
                            "--port",
                            str(port),
                            "--ctx-size",
                            str(context),
                            "--n-gpu-layers",
                            str(layers),
                            "--parallel",
                            "1",
                            *flags,
                            stdout=output,
                            stderr=asyncio.subprocess.STDOUT,
                        )
                    self._processes.append(proc)
                    tasks.create_task(self._wait_ready(proc, url, logfile))
            startup.pop_all()

    async def stop(self) -> None:
        processes, self._processes = self._processes, []
        for proc in processes:
            if proc.returncode is None:
                with suppress(ProcessLookupError):
                    proc.terminate()
        for proc in processes:
            try:
                await asyncio.wait_for(proc.wait(), timeout=5)
            except TimeoutError:
                with suppress(ProcessLookupError):
                    proc.kill()
                await proc.wait()

    @staticmethod
    async def _wait_ready(proc: asyncio.subprocess.Process, url: str, logfile: Path) -> None:
        deadline = asyncio.get_running_loop().time() + 120
        async with httpx.AsyncClient(timeout=2.0, trust_env=False) as client:
            while asyncio.get_running_loop().time() < deadline:
                if proc.returncode is not None:
                    raise RuntimeError(
                        f"llama-server exited with code {proc.returncode}. See {logfile}"
                    )
                with suppress(httpx.HTTPError):
                    response = await client.get(url + "/health")
                    if response.status_code == 200 and proc.returncode is None:
                        return
                await asyncio.sleep(0.5)
        raise TimeoutError(f"llama-server did not become ready at {url}. See {logfile}")
