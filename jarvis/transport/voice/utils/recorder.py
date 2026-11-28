"""Bounded asynchronous reads from a single PortAudio microphone stream."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from .normalizer import SAMPLE_RATE


def device_id(device: str) -> int | str | None:
    return int(device) if device.isdecimal() else device or None


@asynccontextmanager
async def microphone(device: str) -> AsyncIterator[asyncio.Queue[bytes]]:
    try:
        import sounddevice as sd
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "Install the voice extra and the PortAudio system library for microphone input"
        ) from exc

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=32)

    def put(data: bytes) -> None:
        if queue.full():
            queue.get_nowait()
        queue.put_nowait(data)

    def receive(indata, frames, timing, status) -> None:
        loop.call_soon_threadsafe(put, bytes(indata))

    with sd.RawInputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=256,
        device=device_id(device),
        callback=receive,
    ):
        yield queue
