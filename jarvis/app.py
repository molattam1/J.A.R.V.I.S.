"""Compose a configured JARVIS runtime for any transport."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from .brain import Brain, Confirm
from .brain.llm import (
    ChatProvider,
    DemoChat,
    DemoEmbeddings,
    EmbeddingProvider,
    OpenAIChat,
    OpenAIEmbeddings,
)
from .config import Config, LLMConfig, active_chat, active_embeddings, managed_embeddings
from .memory import MemoryStore
from .server_manager import ServerManager


@asynccontextmanager
async def open_brain(cfg: Config, *, confirm: Confirm | None = None) -> AsyncIterator[Brain]:
    memory = MemoryStore(cfg.state_dir)
    memory.initialize()
    servers = ServerManager(cfg) if cfg.llm.mode == "managed" or managed_embeddings(cfg) else None
    if servers is not None:
        await servers.start()
    try:
        active_llm = active_chat(cfg)
        active_embed = active_embeddings(cfg)
        summary = cfg.summary
        summary_config = None
        if summary.provider == "openai":
            if not summary.base_url or not summary.model:
                raise ValueError("Set summary.base_url and summary.model for the openai provider")
            summary_config = LLMConfig(
                base_url=summary.base_url,
                model=summary.model,
                api_key_env=summary.api_key_env,
                send_temperature=False,
                token_parameter=summary.token_parameter,
                timeout=summary.timeout,
                tools=False,
            )
        chat: ChatProvider = DemoChat() if active_llm.provider == "demo" else OpenAIChat(active_llm)
        embedder: EmbeddingProvider | None = None
        if active_embed.provider == "demo":
            embedder = DemoEmbeddings(active_embed.index)
        elif active_embed.provider == "openai":
            identity = ""
            if managed_embeddings(cfg):
                managed = cfg.llm.managed
                model = cfg.resolve(managed.embed_model)
                model_stat = model.stat()
                identity = f"managed:{model}:{model_stat.st_size}:{model_stat.st_mtime_ns}:{managed.embed_pooling}"
            embedder = OpenAIEmbeddings(active_embed, model_identity=identity)
        summarizer: ChatProvider | None = chat if summary.provider == "chat" else None
        if summary_config is not None:
            summarizer = OpenAIChat(summary_config)
        brain = Brain(chat, embedder, memory, cfg, confirm=confirm, summarizer=summarizer)
        try:
            yield brain
        finally:
            try:
                await brain.close_session()
            finally:
                if summarizer is not None and summarizer is not chat:
                    await summarizer.close()
    finally:
        if servers is not None:
            await servers.stop()
