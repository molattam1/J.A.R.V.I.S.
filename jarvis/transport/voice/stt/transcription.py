"""Local and OpenAI-compatible speech-to-text providers."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol

import httpx

from ....brain.llm import api_url, auth_headers
from ....config import Config, STTConfig
from ..utils.normalizer import wav_bytes


class Transcriber(Protocol):
    async def transcribe(self, pcm: bytes) -> str: ...


class Whisper:
    def __init__(self, cfg: STTConfig, model: str):
        try:
            import numpy as np
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "Install the whisper and voice extras to use faster-whisper"
            ) from exc
        self.cfg = cfg
        self.np = np
        self.model = WhisperModel(model, device=cfg.device, compute_type=cfg.compute_type)

    async def transcribe(self, pcm: bytes) -> str:
        def decode() -> str:
            samples = self.np.frombuffer(pcm, dtype="<i2").astype(self.np.float32) / 32768.0
            segments, _ = self.model.transcribe(samples, language=self.cfg.language or None)
            return " ".join(seg.text.strip() for seg in segments).strip()

        return await asyncio.to_thread(decode)


class NeMo:
    def __init__(self, cfg: STTConfig, model: str):
        try:
            from nemo.collections.asr.models import ASRModel, EncDecMultiTaskModel
        except ImportError as exc:
            raise RuntimeError(
                "Install NVIDIA NeMo with its ASR dependencies to use the nemo provider"
            ) from exc
        self.model = (
            ASRModel.restore_from(model, map_location=cfg.device)
            if Path(model).is_file()
            else ASRModel.from_pretrained(model, map_location=cfg.device)
        )
        self.model.eval()
        self.options = {}
        if cfg.language and isinstance(self.model, EncDecMultiTaskModel):
            self.options = {"source_lang": cfg.language, "target_lang": cfg.language}

    async def transcribe(self, pcm: bytes) -> str:
        def decode() -> str:
            with TemporaryDirectory(prefix="jarvis-audio-") as temp:
                path = Path(temp) / "utterance.wav"
                path.write_bytes(wav_bytes(pcm))
                result = self.model.transcribe([str(path)], **self.options)[0]
            return (result if isinstance(result, str) else result.text).strip()

        return await asyncio.to_thread(decode)


class OpenAITranscriber:
    def __init__(self, cfg: STTConfig):
        if not cfg.base_url or not cfg.model:
            raise ValueError("Set voice.stt.base_url and voice.stt.model for the openai provider")
        self.cfg = cfg

    async def transcribe(self, pcm: bytes) -> str:
        data = {"model": self.cfg.model}
        if self.cfg.language:
            data["language"] = self.cfg.language
        async with httpx.AsyncClient(timeout=self.cfg.timeout) as client:
            response = await client.post(
                api_url(self.cfg.base_url, "audio/transcriptions"),
                headers=auth_headers(self.cfg.api_key_env),
                data=data,
                files={"file": ("utterance.wav", wav_bytes(pcm), "audio/wav")},
            )
            response.raise_for_status()
        return response.json()["text"].strip()


def build_transcriber(cfg: Config) -> Transcriber:
    stt = cfg.voice.stt
    if stt.provider == "openai":
        return OpenAITranscriber(stt)
    if not stt.model:
        raise ValueError("Set voice.stt.model for the selected speech recognition provider")
    model = str(cfg.resolve(stt.model)) if cfg.resolve(stt.model).exists() else stt.model
    return NeMo(stt, model) if stt.provider == "nemo" else Whisper(stt, model)
