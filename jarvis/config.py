"""
Configuration — reads/writes jarvis.toml in the project root.

The file is always at <repo>/jarvis.toml.  It is committed to the project so
there is nothing to copy.  Edit it directly, or use /config set inside JARVIS.

Supported keys (for /config set <key> <value>):
  llm.mode                        "connect" | "managed"
  llm.base_url                    e.g. http://localhost:8080
  llm.embed_url                   e.g. http://localhost:8081
  llm.managed.llama_cpp_path      path to llama.cpp project root
  llm.managed.llm_model           path to LLM .gguf file
  llm.managed.embed_model         path to embedding .gguf file
  llm.managed.llm_port            (int, default 8080)
  llm.managed.embed_port          (int, default 8081)
  llm.managed.llm_ctx             context size for LLM (default 4096)
  llm.managed.embed_ctx           context size for embedder (default 512)
  llm.managed.llm_gpu_layers      -1 = all on GPU, 0 = CPU only
  llm.managed.embed_gpu_layers    same for embed model
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

# Always the same file — anchored to the package, not the working directory.
CONFIG_PATH: Path = Path(__file__).parent.parent / "jarvis.toml"

# Ordered list of (key, description) for /config display and tab-completion.
SETTING_KEYS: list[tuple[str, str]] = [
    ("llm.mode",                      '"connect" or "managed"'),
    ("llm.base_url",                   "LLM server URL (connect mode)"),
    ("llm.embed_url",                  "Embed server URL (connect mode)"),
    ("llm.managed.llama_cpp_path",    "Path to llama.cpp project root"),
    ("llm.managed.llm_model",         "Path to LLM .gguf model file"),
    ("llm.managed.embed_model",       "Path to embedding .gguf model file"),
    ("llm.managed.llm_port",          "LLM server port (default 8080)"),
    ("llm.managed.embed_port",        "Embed server port (default 8081)"),
    ("llm.managed.llm_ctx",           "LLM context size tokens (default 4096)"),
    ("llm.managed.embed_ctx",         "Embed context size tokens (default 512)"),
    ("llm.managed.llm_gpu_layers",    "-1=all GPU, 0=CPU only"),
    ("llm.managed.embed_gpu_layers",  "-1=all GPU, 0=CPU only"),
]


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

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


@dataclass
class LLMConfig:
    mode: str = "connect"
    base_url: str = "http://localhost:8080"
    embed_url: str = "http://localhost:8081"
    managed: ManagedConfig = field(default_factory=ManagedConfig)

    @property
    def health_url(self) -> str:
        return self.base_url.rstrip("/") + "/health"

    @property
    def embed_health_url(self) -> str:
        return self.embed_url.rstrip("/") + "/health"


@dataclass
class Config:
    llm: LLMConfig = field(default_factory=LLMConfig)


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------

def load_config() -> Config:
    if not CONFIG_PATH.exists():
        return Config()
    with open(CONFIG_PATH, "rb") as f:
        data = tomllib.load(f)
    return _parse(data)


def _parse(data: dict) -> Config:
    llm_raw = dict(data.get("llm", {}))
    managed_raw = llm_raw.pop("managed", {})

    managed = ManagedConfig(
        llama_cpp_path=str(managed_raw.get("llama_cpp_path", "")),
        llm_model=str(managed_raw.get("llm_model", "")),
        embed_model=str(managed_raw.get("embed_model", "")),
        llm_port=int(managed_raw.get("llm_port", 8080)),
        embed_port=int(managed_raw.get("embed_port", 8081)),
        llm_ctx=int(managed_raw.get("llm_ctx", 4096)),
        embed_ctx=int(managed_raw.get("embed_ctx", 512)),
        llm_gpu_layers=int(managed_raw.get("llm_gpu_layers", -1)),
        embed_gpu_layers=int(managed_raw.get("embed_gpu_layers", 0)),
    )

    m = managed  # shorter alias for defaults below
    llm = LLMConfig(
        mode=str(llm_raw.get("mode", "connect")),
        base_url=str(llm_raw.get("base_url", f"http://localhost:{m.llm_port}")),
        embed_url=str(llm_raw.get("embed_url", f"http://localhost:{m.embed_port}")),
        managed=managed,
    )

    return Config(llm=llm)


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

def save_config(cfg: Config) -> None:
    m = cfg.llm.managed
    lines = [
        "# jarvis.toml — edit directly or use /config set inside JARVIS\n",
        "",
        "[llm]",
        f'mode      = "{cfg.llm.mode}"',
        f'base_url  = "{cfg.llm.base_url}"',
        f'embed_url = "{cfg.llm.embed_url}"',
        "",
        "[llm.managed]",
        f'llama_cpp_path   = "{m.llama_cpp_path}"',
        f'llm_model        = "{m.llm_model}"',
        f'embed_model      = "{m.embed_model}"',
        f"llm_port         = {m.llm_port}",
        f"embed_port       = {m.embed_port}",
        f"llm_ctx          = {m.llm_ctx}",
        f"embed_ctx        = {m.embed_ctx}",
        f"llm_gpu_layers   = {m.llm_gpu_layers}",
        f"embed_gpu_layers = {m.embed_gpu_layers}",
        "",
    ]
    CONFIG_PATH.write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# Get / set individual settings by dotted key
# ---------------------------------------------------------------------------

_INT_KEYS = {
    "llm.managed.llm_port",
    "llm.managed.embed_port",
    "llm.managed.llm_ctx",
    "llm.managed.embed_ctx",
    "llm.managed.llm_gpu_layers",
    "llm.managed.embed_gpu_layers",
}


def get_setting(cfg: Config, key: str) -> str:
    key = key.strip()
    try:
        if key == "llm.mode":              return cfg.llm.mode
        if key == "llm.base_url":          return cfg.llm.base_url
        if key == "llm.embed_url":         return cfg.llm.embed_url
        attr = key.removeprefix("llm.managed.")
        if attr != key:
            return str(getattr(cfg.llm.managed, attr))
    except AttributeError:
        pass
    raise KeyError(key)


def set_setting(cfg: Config, key: str, value: str) -> None:
    """Mutates cfg in-place."""
    key = key.strip()
    if key == "llm.mode":
        if value not in ("connect", "managed"):
            raise ValueError('llm.mode must be "connect" or "managed"')
        cfg.llm.mode = value
        return
    if key == "llm.base_url":
        cfg.llm.base_url = value
        return
    if key == "llm.embed_url":
        cfg.llm.embed_url = value
        return
    attr = key.removeprefix("llm.managed.")
    if attr != key:
        if not hasattr(cfg.llm.managed, attr):
            raise KeyError(key)
        typed: int | str = int(value) if key in _INT_KEYS else value
        setattr(cfg.llm.managed, attr, typed)
        return
    raise KeyError(key)
