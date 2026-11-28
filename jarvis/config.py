"""Configuration shared by all JARVIS entry points."""

from __future__ import annotations

import json
import os
import tomllib
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from urllib.parse import urlsplit


@dataclass
class ManagedConfig:
    llama_cpp_path: str = ""
    llm_model: str = ""
    embed_model: str = ""
    llm_port: int = 8080
    embed_port: int = 8081
    llm_ctx: int = 4096
    embed_ctx: int = 512
    llm_gpu_layers: int = -1
    embed_gpu_layers: int = 0
    embed_pooling: str = ""


@dataclass
class LLMConfig:
    mode: str = "connect"
    provider: str = "openai"
    base_url: str = "http://127.0.0.1:8080"
    model: str = ""
    api_key_env: str = ""
    tools: bool = True
    temperature: float = 0.7
    send_temperature: bool = True
    token_parameter: str = "max_tokens"
    max_tokens: int = 1024
    context_chars: int = 8000
    timeout: float = 120.0
    managed: ManagedConfig = field(default_factory=ManagedConfig)


@dataclass
class EmbeddingConfig:
    mode: str = "auto"
    provider: str = "openai"
    base_url: str = "http://127.0.0.1:8081"
    model: str = ""
    api_key_env: str = ""
    index: str = ""
    batch_size: int = 32
    chunk_chars: int = 1000
    chunk_overlap: int = 100
    timeout: float = 10.0


@dataclass
class SummaryConfig:
    provider: str = "extractive"
    base_url: str = ""
    model: str = ""
    api_key_env: str = ""
    max_tokens: int = 96
    token_parameter: str = "max_tokens"
    timeout: float = 8.0


@dataclass
class WakeConfig:
    provider: str = "none"
    model: str = "hey_jarvis"
    threshold: float = 0.5


@dataclass
class VADConfig:
    provider: str = "energy"
    model: str = ""
    threshold: float = 0.02


@dataclass
class STTConfig:
    provider: str = "faster-whisper"
    model: str = "base"
    device: str = "cpu"
    compute_type: str = "int8"
    language: str = ""
    base_url: str = ""
    api_key_env: str = ""
    timeout: float = 60.0


@dataclass
class TTSConfig:
    provider: str = "none"
    model: str = ""
    voice: str = ""
    language: str = "b"
    device: str = "cpu"
    speed: float = 1.0
    base_url: str = ""
    api_key_env: str = ""
    timeout: float = 60.0


@dataclass
class VoiceConfig:
    input_device: str = ""
    output_device: str = ""
    silence_seconds: float = 0.8
    start_timeout: float = 5.0
    max_seconds: float = 20.0
    wake: WakeConfig = field(default_factory=WakeConfig)
    vad: VADConfig = field(default_factory=VADConfig)
    stt: STTConfig = field(default_factory=STTConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)


@dataclass
class ToolConfig:
    confirm_local: bool = False
    network: bool = True


def config_path() -> Path:
    override = os.getenv("JARVIS_CONFIG")
    if override:
        return Path(override).expanduser().resolve()
    local = Path.cwd() / "jarvis.toml"
    return local if local.is_file() else Path.home() / ".config" / "jarvis" / "jarvis.toml"


@dataclass
class Config:
    llm: LLMConfig = field(default_factory=LLMConfig)
    embeddings: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    summary: SummaryConfig = field(default_factory=SummaryConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    tools: ToolConfig = field(default_factory=ToolConfig)
    data_dir: str = ""
    path: Path = field(default_factory=config_path)
    state_override: Path | None = None

    def resolve(self, value: str) -> Path:
        return (self.path.parent / Path(value).expanduser()).resolve()

    @property
    def state_dir(self) -> Path:
        return self.state_override or self.resolve(
            os.getenv("JARVIS_DATA_DIR") or self.data_dir or "data"
        )


def _settings(section: Any, prefix: str = "") -> dict[str, tuple[Any, str]]:
    result = {}
    for item in fields(section):
        value = getattr(section, item.name)
        key = prefix + item.name
        if item.name in {"path", "state_override"} and isinstance(section, Config):
            continue
        if hasattr(value, "__dataclass_fields__"):
            result.update(_settings(value, key + "."))
        else:
            result[key] = (section, item.name)
    return result


SETTING_KEYS = [
    (key, type(getattr(section, name)).__name__)
    for key, (section, name) in _settings(Config()).items()
]


def _validate(cfg: Config) -> None:
    choices = {
        "llm.mode": {"connect", "managed"},
        "llm.provider": {"openai", "demo"},
        "embeddings.mode": {"auto", "connect", "managed"},
        "embeddings.provider": {"openai", "demo", "none"},
        "summary.provider": {"extractive", "chat", "openai"},
        "llm.token_parameter": {"max_tokens", "max_completion_tokens"},
        "summary.token_parameter": {"max_tokens", "max_completion_tokens"},
        "llm.managed.embed_pooling": {"", "mean", "cls", "last"},
        "voice.wake.provider": {"none", "openwakeword"},
        "voice.vad.provider": {"energy", "silero"},
        "voice.stt.provider": {"faster-whisper", "nemo", "openai"},
        "voice.tts.provider": {"none", "kokoro", "openai"},
    }
    for key, allowed in choices.items():
        if get_setting(cfg, key) not in allowed:
            raise ValueError(
                f"{key} must be one of {', '.join(repr(option) for option in sorted(allowed))}"
            )

    if cfg.llm.mode == "managed" and cfg.llm.provider != "openai":
        raise ValueError('Managed chat requires llm.provider = "openai"')
    if cfg.embeddings.mode == "managed" and cfg.embeddings.provider != "openai":
        raise ValueError('Managed embeddings require embeddings.provider = "openai"')
    if cfg.llm.mode == "managed" and managed_embeddings(cfg):
        if cfg.llm.managed.llm_port == cfg.llm.managed.embed_port:
            raise ValueError("Managed chat and embeddings must use different ports")
    if not 0 <= cfg.embeddings.chunk_overlap < cfg.embeddings.chunk_chars:
        raise ValueError("embeddings.chunk_overlap must be smaller than embeddings.chunk_chars")
    if not all(0 < port < 65536 for port in (cfg.llm.managed.llm_port, cfg.llm.managed.embed_port)):
        raise ValueError("Managed ports must be between 1 and 65535")
    for key in (
        "llm.max_tokens",
        "llm.context_chars",
        "llm.timeout",
        "embeddings.batch_size",
        "embeddings.timeout",
        "summary.timeout",
        "summary.max_tokens",
        "llm.managed.llm_ctx",
        "llm.managed.embed_ctx",
        "voice.silence_seconds",
        "voice.start_timeout",
        "voice.max_seconds",
        "voice.stt.timeout",
        "voice.tts.timeout",
        "voice.tts.speed",
    ):
        if not 0 < float(get_setting(cfg, key)) < float("inf"):
            raise ValueError(f"{key} must be positive and finite")
    for key, upper in (
        ("llm.temperature", 2),
        ("voice.vad.threshold", 1),
        ("voice.wake.threshold", 1),
    ):
        if not 0 <= float(get_setting(cfg, key)) <= upper:
            raise ValueError(f"{key} must be between 0 and {upper}")
    if cfg.llm.mode == "connect" and cfg.llm.provider == "openai":
        _validate_url(cfg.llm.base_url, "llm")
    if not managed_embeddings(cfg) and cfg.embeddings.provider == "openai":
        _validate_url(cfg.embeddings.base_url, "embeddings")
    if cfg.summary.base_url:
        _validate_url(cfg.summary.base_url, "summary")
    # Provider-specific settings can be filled in from the text CLI.
    for section, key in ((cfg.voice.stt, "voice.stt"), (cfg.voice.tts, "voice.tts")):
        if section.base_url:
            _validate_url(section.base_url, key)


def _validate_url(value: str, key: str) -> None:
    url = urlsplit(value)
    if (
        url.scheme not in {"http", "https"}
        or not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
    ):
        raise ValueError(
            f"{key}.base_url must be an HTTP(S) API URL without credentials, query, or fragment"
        )


def load_config(path: Path | None = None) -> Config:
    explicit = path is not None or bool(os.getenv("JARVIS_CONFIG"))
    path = path.expanduser().resolve() if path is not None else config_path()
    cfg = Config(path=path)
    if not path.exists():
        if explicit:
            raise FileNotFoundError(f"Config file not found: {path}")
        return cfg
    with path.open("rb") as source:
        data = tomllib.load(source)
    # Preserve the endpoint used by older jarvis.toml files.
    llm = data.get("llm")
    if isinstance(llm, dict) and "embed_url" in llm:
        data.setdefault("embeddings", {}).setdefault("base_url", llm.pop("embed_url"))
    settings = _settings(cfg)

    def load_section(values: dict[str, Any], prefix: str = "") -> None:
        for name, value in values.items():
            key = prefix + name
            if isinstance(value, dict) and any(k.startswith(key + ".") for k in settings):
                load_section(value, key + ".")
                continue
            if key not in settings:
                raise ValueError(f"Unknown setting: {key}")
            target, attr = settings[key]
            current = getattr(target, attr)
            valid = type(value) is type(current) or (type(current) is float and type(value) is int)
            if not valid:
                raise ValueError(f"{key} must be {type(current).__name__}")
            setattr(target, attr, float(value) if type(current) is float else value)

    load_section(data)
    _validate(cfg)
    return cfg


def active_chat(cfg: Config) -> LLMConfig:
    if cfg.llm.mode == "managed":
        return replace(
            cfg.llm,
            base_url=f"http://127.0.0.1:{cfg.llm.managed.llm_port}",
            api_key_env="",
            model=cfg.llm.model or "jarvis-chat",
        )
    return cfg.llm


def managed_embeddings(cfg: Config) -> bool:
    mode = cfg.llm.mode if cfg.embeddings.mode == "auto" else cfg.embeddings.mode
    return mode == "managed" and cfg.embeddings.provider == "openai"


def active_embeddings(cfg: Config) -> EmbeddingConfig:
    if managed_embeddings(cfg):
        return replace(
            cfg.embeddings,
            base_url=f"http://127.0.0.1:{cfg.llm.managed.embed_port}",
            api_key_env="",
            model=cfg.embeddings.model or "jarvis-embed",
        )
    return cfg.embeddings


def get_setting(cfg: Config, key: str) -> str:
    target, name = _settings(cfg)[key.strip()]
    value = getattr(target, name)
    return str(value).lower() if isinstance(value, bool) else str(value)


def set_setting(cfg: Config, key: str, value: str) -> None:
    key = key.strip()
    if key == "llm.embed_url":
        key = "embeddings.base_url"
    target, name = _settings(cfg)[key]
    previous = getattr(target, name)
    if isinstance(previous, bool):
        if value.lower() not in {"true", "false"}:
            raise ValueError(f"{key} must be true or false")
        updated = value.lower() == "true"
    else:
        updated = type(previous)(value)
    setattr(target, name, updated)
    try:
        _validate(cfg)
    except ValueError:
        setattr(target, name, previous)
        raise


def save_config(cfg: Config) -> None:
    lines = []
    groups: dict[str, list[str]] = {}
    for key, (target, name) in _settings(cfg).items():
        group, _, name = key.rpartition(".")
        value = getattr(target, name)
        rendered = json.dumps(value, ensure_ascii=False).replace(chr(127), r"\u007f")
        groups.setdefault(group, []).append(f"{name} = {rendered}")
    for group, values in sorted(groups.items()):
        if group:
            lines.append(f"[{group}]")
        lines.extend(values)
        lines.append("")
    cfg.path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=cfg.path.parent, delete=False) as file:
        temp = Path(file.name)
        try:
            file.write("\n".join(lines))
            file.close()
            temp.replace(cfg.path)
        finally:
            temp.unlink(missing_ok=True)
