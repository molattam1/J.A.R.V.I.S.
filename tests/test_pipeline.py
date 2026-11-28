import asyncio
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
import sqlite_vec

from jarvis.app import open_brain
from jarvis.brain import Brain
from jarvis.brain.llm import DemoChat, OpenAIChat, OpenAIEmbeddings, Text, ToolCalls
from jarvis.config import (
    Config,
    EmbeddingConfig,
    LLMConfig,
    ToolConfig,
    load_config,
    save_config,
    set_setting,
)
from jarvis.memory import MemoryStore
from jarvis.memory.corpus import ingest


def test_config_migrates_legacy_settings_and_round_trips(tmp_path, monkeypatch):
    monkeypatch.delenv("JARVIS_DATA_DIR", raising=False)
    path = tmp_path / "jarvis.toml"
    path.write_text('[llm]\nmode = "connect"\nembed_url = "http://localhost:1234/v1"\n')
    cfg = load_config(path)
    assert cfg.embeddings.base_url == "http://localhost:1234/v1"
    set_setting(cfg, "data_dir", "some dir/資料")
    set_setting(cfg, "voice.tts.voice", 'voice with "quotes"')
    set_setting(cfg, "voice.tts.speed", "1.15")
    set_setting(cfg, "summary.provider", "chat")
    set_setting(cfg, "tools.confirm_local", "true")
    with pytest.raises(ValueError, match="positive"):
        set_setting(cfg, "voice.tts.speed", "0")
    save_config(cfg)
    assert load_config(path) == cfg
    assert cfg.state_dir == tmp_path / "some dir/資料"


def test_openai_streams_tool_fragments_and_sets_model_and_auth(monkeypatch):
    monkeypatch.setenv("JARVIS_TEST_KEY", "test-only")
    events = [
        {"choices": [{"delta": {"content": "Hello"}}]},
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call-1",
                                "function": {"name": "calculator", "arguments": '{"expression"'},
                            },
                        ]
                    }
                }
            ]
        },
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "function": {"arguments": ': "2+2"}'}},
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        },
    ]

    def handler(request):
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-only"
        assert json.loads(request.content)["model"] == "chat-model"
        return httpx.Response(
            200, text="".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n"
        )

    async def run():
        chat = OpenAIChat(
            LLMConfig(
                base_url="https://example.test/v1",
                model="chat-model",
                api_key_env="JARVIS_TEST_KEY",
            ),
            transport=httpx.MockTransport(handler),
        )
        try:
            result = [event async for event in chat.stream([{"role": "user", "content": "Hi"}])]
        finally:
            await chat.close()
        assert result == [
            Text("Hello"),
            ToolCalls(
                [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "calculator",
                            "arguments": '{"expression": "2+2"}',
                        },
                    }
                ]
            ),
        ]

    asyncio.run(run())


def test_openai_embedding_discovery_batching_and_order():
    calls = []

    def handler(request):
        calls.append(request.url.path)
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "embedder"}]})
        body = json.loads(request.content)
        assert body["model"] == "embedder"
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": i, "embedding": [float(text)]}
                    for i, text in reversed(list(enumerate(body["input"])))
                ]
            },
        )

    async def run():
        embedder = OpenAIEmbeddings(
            EmbeddingConfig(batch_size=2), transport=httpx.MockTransport(handler)
        )
        try:
            result = await embedder.embed(["1", "2", "3"])
        finally:
            await embedder.close()
        assert result.vectors == [[1.0], [2.0], [3.0]]
        assert result.index.endswith("/v1/embedder")

    asyncio.run(run())
    assert calls == ["/v1/models", "/v1/embeddings", "/v1/embeddings"]


def test_embeddings_are_isolated_and_reingestion_is_atomic(tmp_path):
    memory = MemoryStore(tmp_path)
    memory.initialize()
    assert (
        memory.replace_document("sample.txt", "model-a", ["first", "second"], [[1, 0], [0, 1]]) == 2
    )
    memory.replace_document("sample.txt", "model-b", ["unrelated"], [[1, 0]])
    memory.replace_document("sample.txt", "model-c", ["third dimension"], [[1, 0, 0]])
    assert memory.search("corpus", "model-a", [1, 0], 2)[0]["content"] == "first"
    assert memory.search("corpus", "model-b", [1, 0], 2)[0]["content"] == "unrelated"
    assert memory.search("corpus", "model-c", [1, 0, 0], 2)[0]["content"] == "third dimension"
    assert memory.search("corpus", "never-used", [1, 0], 2) == []
    with pytest.raises(ValueError, match="expects 2 dimensions"):
        memory.replace_document("sample.txt", "model-a", ["bad"], [[1]])
    with pytest.raises(ValueError, match="non-finite"):
        memory.replace_document("sample.txt", "model-a", ["bad"], [[float("nan"), 0]])
    assert {row["content"] for row in memory.search("corpus", "model-a", [1, 0], 2)} == {
        "first",
        "second",
    }
    memory.replace_document("sample.txt", "model-a", ["latest"], [[1, 0]])
    assert memory.counts() == (0, 3, 0)
    assert memory.forget_document("sample.txt") == 3


def test_legacy_vec_tables_remain_searchable(tmp_path):
    memory = MemoryStore(tmp_path)
    with sqlite3.connect(memory.db_path) as conn:
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.execute(
            "CREATE VIRTUAL TABLE corpus USING vec0("
            "id INTEGER PRIMARY KEY, content TEXT, embedding FLOAT[2], "
            "source TEXT, chunk_index INTEGER, timestamp TEXT)"
        )
        conn.execute(
            "INSERT INTO corpus(content, embedding, source, chunk_index, timestamp) "
            "VALUES ('kept', '[0,1]', 'old.txt', 0, '2025-01-01')"
        )
    memory.initialize()
    assert memory.search("corpus", "legacy", [0, 1], 1)[0]["content"] == "kept"
    assert memory.search("corpus", "new-model", [0, 1], 1) == []
    assert memory.corpus_sources() == [("old.txt", 1, "2025-01-01")]


def test_demo_tools_retrieval_and_persistence(tmp_path):
    cfg = Config(
        llm=LLMConfig(provider="demo"),
        embeddings=EmbeddingConfig(provider="demo"),
        state_override=tmp_path,
        tools=ToolConfig(network=False),
    )

    async def run():
        async with open_brain(cfg) as brain:
            assert brain.embedder is not None
            assert (
                await ingest(
                    "A project about red pandas.", "pandas.txt", brain.embedder, brain.memory
                )
                == 1
            )
            assert "red pandas" in await brain.assemble_context("red pandas")
            assert "Demo tool result" in await brain.think("demo:clock")
            assert "demo:clock" in await brain._execute("session_recall", {"query": "clock"})
            schemas = {schema["function"]["name"] for schema in brain.tool_schemas}
            assert not schemas.intersection({"shell", "read_file", "write_file", "web"})
            assert "unavailable" in await brain._execute("shell", {})
        async with open_brain(cfg) as brain:
            assert brain.memory.counts() == (1, 1, 0)
            assert "demo:clock" in await brain._execute("recall", {"query": "clock"})

    asyncio.run(run())


def test_chat_only_still_saves_and_recalls_sessions(tmp_path):
    cfg = Config(
        llm=LLMConfig(provider="demo"),
        embeddings=EmbeddingConfig(provider="none"),
        state_override=tmp_path,
    )

    async def run():
        async with open_brain(cfg) as brain:
            await brain.think("The launch codeword is Orchid")
        async with open_brain(cfg) as brain:
            assert "Orchid" in await brain._execute("recall", {"query": "orchid"})

    asyncio.run(run())


def test_local_tools_require_confirmation_and_note_paths_are_contained(tmp_path):
    cfg = Config(tools=ToolConfig(confirm_local=True, network=False))
    memory = MemoryStore(tmp_path)
    memory.initialize()

    async def deny(name, arguments):
        assert name == "read_file"
        return False

    async def run():
        brain = Brain(DemoChat(), None, memory, cfg, confirm=deny)
        assert "declined" in await brain._execute("read_file", {"path": str(tmp_path / "test.txt")})
        assert "filename" in await brain._execute("note", {"content": "test", "filename": "../bad"})
        assert "Note saved" in await brain._execute(
            "note", {"content": "hello", "filename": "note.md"}
        )

    asyncio.run(run())
    assert not (tmp_path / "bad").exists()
    assert (memory.notes_dir / "note.md").read_text() == "hello"


def test_module_entrypoint_demo_ignores_personal_state(tmp_path):
    real_state = tmp_path / "personal"
    out = subprocess.run(
        [sys.executable, "-m", "jarvis.main", "--demo", "--prompt", "hello"],
        cwd=tmp_path,
        env=os.environ | {"JARVIS_DATA_DIR": str(real_state)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout == "Offline demo received: hello\n"
    assert not real_state.exists()


def test_managed_start_cleans_up_on_partial_spawn_failure(tmp_path, monkeypatch):
    from jarvis.server_manager import ServerManager

    config = Config(path=tmp_path / "jarvis.toml", state_override=tmp_path / "data")
    config.llm.mode = "managed"
    for name in ("chat.gguf", "embed.gguf", "llama-server"):
        (tmp_path / name).touch()
    config.llm.managed.llm_model = "chat.gguf"
    config.llm.managed.embed_model = "embed.gguf"
    config.llm.managed.llama_cpp_path = "llama-server"

    class Process:
        returncode = None

        def terminate(self):
            self.returncode = 0

        async def wait(self):
            return self.returncode

    first = Process()

    async def launch(binary, *args, **kwargs):
        assert Path(binary) == tmp_path / "llama-server"
        if str(tmp_path / "embed.gguf") in args:
            raise OSError("simulated spawn failure")
        return first

    async def run():
        monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
        manager = ServerManager(config)
        with pytest.raises(ExceptionGroup) as failure:
            await manager.start()
        assert isinstance(failure.value.exceptions[0], OSError)
        assert first.returncode == 0

    asyncio.run(run())


def test_chat_and_embeddings_can_be_managed_independently(tmp_path):
    from jarvis.config import active_chat, active_embeddings

    path = tmp_path / "jarvis.toml"
    path.write_text(
        '[llm]\nmode = "managed"\n'
        '[embeddings]\nmode = "connect"\nbase_url = "https://embed.example.test/v1"\n'
    )
    cfg = load_config(path)
    assert active_chat(cfg).model == "jarvis-chat"
    assert active_embeddings(cfg).base_url == "https://embed.example.test/v1"

    path.write_text('[llm]\nmodel = "remote-chat"\n[embeddings]\nmode = "managed"\n')
    cfg = load_config(path)
    assert active_chat(cfg).model == "remote-chat"
    assert active_embeddings(cfg).model == "jarvis-embed"


def test_openai_chat_can_omit_temperature_and_change_token_parameter():
    def handler(request):
        body = json.loads(request.content)
        assert body["max_completion_tokens"] == 1024
        assert "temperature" not in body and "max_tokens" not in body
        return httpx.Response(200, json={"choices": [{"message": {"content": "Hello"}}]})

    async def run():
        adapter = OpenAIChat(
            LLMConfig(token_parameter="max_completion_tokens", send_temperature=False),
            transport=httpx.MockTransport(handler),
        )
        try:
            assert [event async for event in adapter.stream([])] == [Text("Hello")]
        finally:
            await adapter.close()

    asyncio.run(run())


def test_all_modules_can_import_with_only_core_dependencies():
    from importlib import import_module
    from pkgutil import walk_packages

    import jarvis

    for module in walk_packages(jarvis.__path__, prefix="jarvis."):
        import_module(module.name)
