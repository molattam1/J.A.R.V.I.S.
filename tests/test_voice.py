import asyncio
import struct

from jarvis.transport.voice.stt.pipeline import capture_utterance
from jarvis.transport.voice.utils.normalizer import (
    SAMPLE_RATE,
    VAD_FRAMES,
    WAKE_FRAMES,
    read_wav,
    wav_bytes,
)


def pcm(frames, level):
    return struct.pack("<h", level) * frames


async def audio_from(data):
    for offset in range(0, len(data), 512):
        yield data[offset : offset + 512]


class Detector:
    def reset(self):
        pass

    def active(self, block):
        return block == pcm(VAD_FRAMES, 7)

    def detects(self, block):
        return block == pcm(WAKE_FRAMES, 3)


def test_wake_is_excluded_and_pcm_is_segmented_without_an_audio_device():
    trigger = pcm(WAKE_FRAMES, 3)
    silence = pcm(VAD_FRAMES, 0)
    speech = pcm(VAD_FRAMES, 7)
    audio = trigger + silence + speech * 2 + silence * 5
    segment = asyncio.run(
        capture_utterance(
            audio_from(audio),
            Detector(),
            Detector(),
            silence_seconds=0.05,
            start_timeout=1,
            max_seconds=10,
        )
    )
    assert segment == silence + speech * 2 + silence * 2
    assert read_wav(wav_bytes(segment)) == (segment, SAMPLE_RATE, 1)


def test_capture_times_out_on_silence_and_caps_long_speech():
    silence = pcm(VAD_FRAMES, 0)
    speech = pcm(VAD_FRAMES, 7)
    assert (
        asyncio.run(
            capture_utterance(
                audio_from(silence * 8),
                Detector(),
                None,
                silence_seconds=1,
                start_timeout=0.05,
                max_seconds=10,
            )
        )
        is None
    )
    assert (
        asyncio.run(
            capture_utterance(
                audio_from(speech * 8),
                Detector(),
                None,
                silence_seconds=1,
                start_timeout=1,
                max_seconds=0.05,
            )
        )
        == speech * 2
    )


def test_voice_routes_recognized_speech_through_the_shared_pipeline(tmp_path, monkeypatch):
    from contextlib import asynccontextmanager

    import jarvis.transport.voice as voice
    from jarvis.app import open_brain
    from jarvis.config import Config, EmbeddingConfig, LLMConfig

    heard = []
    prompts = iter(["hello from voice", "exit"])

    class Prompt:
        async def prompt_async(self, _label):
            return ""

    class Transcriber:
        async def transcribe(self, audio):
            assert pcm(VAD_FRAMES, 7) in audio
            return next(prompts)

    class Speaker:
        async def speak(self, text):
            heard.append(text)

    @asynccontextmanager
    async def input_device(_device):
        queue = asyncio.Queue()
        for frame in [pcm(VAD_FRAMES, 7), pcm(VAD_FRAMES, 0), pcm(VAD_FRAMES, 0)]:
            queue.put_nowait(frame)
        yield queue

    monkeypatch.setattr(voice, "PromptSession", Prompt)
    monkeypatch.setattr(voice, "EnergyVAD", lambda threshold: Detector())
    monkeypatch.setattr(voice, "microphone", input_device)
    monkeypatch.setattr(voice, "build_transcriber", lambda cfg: Transcriber())
    monkeypatch.setattr(voice, "build_speaker", lambda tts, device: Speaker())
    cfg = Config(
        llm=LLMConfig(provider="demo"),
        embeddings=EmbeddingConfig(provider="none"),
        state_override=tmp_path,
    )
    cfg.voice.silence_seconds = 0.05

    async def run():
        async with open_brain(cfg) as brain:
            await voice.run(brain, cfg)
            assert brain.current_session_turns[0]["user"] == "hello from voice"

    asyncio.run(run())
    assert heard == ["Offline demo received: hello from voice"]
