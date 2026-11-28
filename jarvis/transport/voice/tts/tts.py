"""Local and HTTP speech synthesis with in-memory playback."""

import asyncio
from importlib.util import find_spec
from typing import Protocol

import httpx

from ....brain.llm import api_url, auth_headers
from ....config import TTSConfig
from ..utils.normalizer import read_wav
from ..utils.recorder import device_id


class Speaker(Protocol):
    async def speak(self, text: str) -> None: ...


class KokoroSpeaker:
    def __init__(self, cfg: TTSConfig, device: str):
        if not cfg.voice:
            raise ValueError("Set voice.tts.voice for Kokoro")
        try:
            import sounddevice as sd
            from kokoro import KPipeline
        except (ImportError, OSError) as exc:
            raise RuntimeError("Install the kokoro and voice extras for local synthesis") from exc
        if (
            cfg.language.lower() in {"a", "b", "en-us", "en-gb"}
            and find_spec("en_core_web_sm") is None
        ):
            raise RuntimeError(
                "English Kokoro speech needs the spaCy model en_core_web_sm. "
                "See docs/architecture.md for the installation command."
            )
        self.sd = sd
        self.cfg = cfg
        self.device = device
        self.model = KPipeline(
            lang_code=cfg.language, repo_id=cfg.model or "hexgrad/Kokoro-82M", device=cfg.device
        )

    async def speak(self, text: str) -> None:
        def play() -> None:
            with self.sd.OutputStream(
                samplerate=24000, channels=1, device=device_id(self.device)
            ) as stream:
                for _, _, audio in self.model(text, voice=self.cfg.voice, speed=self.cfg.speed):
                    stream.write(audio.detach().cpu().numpy().reshape(-1, 1))

        await asyncio.to_thread(play)


class OpenAISpeaker:
    def __init__(self, cfg: TTSConfig, device: str):
        if not (cfg.base_url and cfg.model and cfg.voice):
            raise ValueError(
                "Set voice.tts.base_url, voice.tts.model, and voice.tts.voice for the openai provider"
            )
        self.cfg = cfg
        self.device = device

    async def speak(self, text: str) -> None:
        async with httpx.AsyncClient(timeout=self.cfg.timeout) as client:
            response = await client.post(
                api_url(self.cfg.base_url, "audio/speech"),
                headers=auth_headers(self.cfg.api_key_env),
                json={
                    "model": self.cfg.model,
                    "voice": self.cfg.voice,
                    "input": text,
                    "response_format": "wav",
                    "speed": self.cfg.speed,
                },
            )
            response.raise_for_status()
        pcm, rate, channels = read_wav(response.content)

        def play() -> None:
            import sounddevice as sd

            with sd.RawOutputStream(
                samplerate=rate, channels=channels, dtype="int16", device=device_id(self.device)
            ) as stream:
                stream.write(pcm)

        await asyncio.to_thread(play)


def build_speaker(cfg: TTSConfig, device: str) -> Speaker | None:
    if cfg.provider == "none":
        return None
    if cfg.provider == "openai":
        return OpenAISpeaker(cfg, device)
    return KokoroSpeaker(cfg, device)
