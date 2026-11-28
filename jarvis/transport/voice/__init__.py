"""Voice transport for the shared conversation pipeline."""

import asyncio
from collections.abc import AsyncIterator

from prompt_toolkit import PromptSession

from ...brain import Brain
from ...config import Config
from .stt.pipeline import capture_utterance
from .stt.transcription import build_transcriber
from .stt.vad import EnergyVAD, SileroVAD
from .stt.wakeword import OpenWakeWord
from .tts.tts import build_speaker
from .utils.recorder import microphone


async def _blocks(queue: asyncio.Queue[bytes]) -> AsyncIterator[bytes]:
    while True:
        try:
            yield await asyncio.wait_for(queue.get(), timeout=3)
        except TimeoutError as exc:
            raise RuntimeError(
                "The microphone stopped delivering audio. Check the selected input device."
            ) from exc


async def run(brain: Brain, cfg: Config) -> None:
    voice = cfg.voice
    wake = None
    if voice.wake.provider == "openwakeword":
        model = voice.wake.model
        if cfg.resolve(model).is_file():
            model = str(cfg.resolve(model))
        wake = OpenWakeWord(model, voice.wake.threshold)
    vad = (
        SileroVAD(str(cfg.resolve(voice.vad.model)) if voice.vad.model else "", voice.vad.threshold)
        if voice.vad.provider == "silero"
        else EnergyVAD(voice.vad.threshold)
    )
    transcriber = await asyncio.to_thread(build_transcriber, cfg)
    speaker = await asyncio.to_thread(build_speaker, voice.tts, voice.output_device)

    prompt = PromptSession() if wake is None else None
    print("JARVIS voice ready. Say 'exit' or press Ctrl+C to stop.", flush=True)
    while True:
        if prompt is not None:
            try:
                await prompt.prompt_async("Press Enter to talk. ")
            except EOFError:
                return
        async with microphone(voice.input_device) as queue:
            print("Waiting for wake word…" if wake else "Speak now…", flush=True)
            pcm = await capture_utterance(
                _blocks(queue),
                vad,
                wake,
                silence_seconds=voice.silence_seconds,
                start_timeout=voice.start_timeout,
                max_seconds=voice.max_seconds,
            )
        if pcm is None:
            continue
        query = await transcriber.transcribe(pcm)
        if not query:
            continue
        print(f"You: {query}", flush=True)
        if query.casefold().strip(".!? ") in {"exit", "quit"}:
            return
        print("JARVIS: ", end="", flush=True)
        tokens = []
        async for event in brain.think_stream(query):
            if isinstance(event, str):
                print(event, end="", flush=True)
                tokens.append(event)
        print()
        if speaker is not None and tokens:
            await speaker.speak("".join(tokens))
