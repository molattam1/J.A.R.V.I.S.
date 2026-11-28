"""Wake detection and utterance segmentation over a continuous PCM stream."""

from collections import deque
from collections.abc import AsyncIterator

from ..utils.normalizer import SAMPLE_RATE, VAD_FRAMES, WAKE_FRAMES
from .vad import VoiceDetector
from .wakeword import WakeDetector


async def capture_utterance(
    audio: AsyncIterator[bytes],
    vad: VoiceDetector,
    wake: WakeDetector | None,
    *,
    silence_seconds: float,
    start_timeout: float,
    max_seconds: float,
) -> bytes | None:
    vad.reset()
    if wake is not None:
        wake.reset()

    # Keep 160 ms of pre-roll when VAD first detects speech.
    pre_roll: deque[bytes] = deque(maxlen=5)
    frames: list[bytes] = []
    buffer = bytearray()
    waited = silent = 0
    async for data in audio:
        buffer.extend(data)
        while len(buffer) >= (WAKE_FRAMES if wake else VAD_FRAMES) * 2:
            size = (WAKE_FRAMES if wake else VAD_FRAMES) * 2
            block = bytes(buffer[:size])
            del buffer[:size]
            if wake is not None:
                if wake.detects(block):
                    wake = None
                continue

            active = vad.active(block)
            if not frames and not active:
                pre_roll.append(block)
                waited += VAD_FRAMES
                if waited >= start_timeout * SAMPLE_RATE:
                    return None
                continue
            if not frames:
                frames.extend(pre_roll)
            frames.append(block)
            silent = 0 if active else silent + VAD_FRAMES
            if (
                silent >= silence_seconds * SAMPLE_RATE
                or len(frames) * VAD_FRAMES >= max_seconds * SAMPLE_RATE
            ):
                return b"".join(frames)
    return b"".join(frames) if frames else None
