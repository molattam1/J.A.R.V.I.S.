"""Command-line entry points for JARVIS."""

import argparse
import asyncio
import logging
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .app import open_brain
from .config import Config, EmbeddingConfig, LLMConfig, ToolConfig, load_config


async def _run(cfg: Config, args: argparse.Namespace) -> None:
    if args.transcribe:
        from .transport.voice.stt.transcription import build_transcriber
        from .transport.voice.utils.normalizer import SAMPLE_RATE, read_wav

        pcm, rate, channels = read_wav(args.transcribe.expanduser().read_bytes())
        if rate != SAMPLE_RATE or channels != 1:
            raise ValueError("Transcription input must be a mono 16 kHz WAV file")
        transcriber = await asyncio.to_thread(build_transcriber, cfg)
        print(await transcriber.transcribe(pcm))
        return

    confirm = None
    if not args.voice and args.prompt is None and cfg.tools.confirm_local and sys.stdin.isatty():
        from .transport.cli import confirm_tool

        confirm = confirm_tool

    async with open_brain(cfg, confirm=confirm) as brain:
        if args.prompt is not None:
            async for event in brain.think_stream(args.prompt):
                if isinstance(event, str):
                    print(event, end="", flush=True)
            print()
        elif args.voice:
            from .transport.voice import run

            await run(brain, cfg)
        else:
            from .transport.cli import CLITransport

            await CLITransport(brain, cfg).run()


def _exceptions(group: ExceptionGroup):
    for error in group.exceptions:
        if isinstance(error, ExceptionGroup):
            yield from _exceptions(error)
        else:
            yield error


def main() -> int:
    parser = argparse.ArgumentParser(description="JARVIS local-first assistant")
    parser.add_argument("--config", type=Path, help="Path to a JARVIS TOML configuration")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--voice", action="store_true", help="Use microphone input and optional speech output"
    )
    mode.add_argument("--prompt", help="Stream a single text prompt")
    mode.add_argument(
        "--transcribe", metavar="WAV", type=Path, help="Transcribe a mono 16 kHz PCM WAV file"
    )
    parser.add_argument(
        "--demo", action="store_true", help="Use offline demo providers and temporary session data"
    )
    args = parser.parse_args()
    if args.demo and (args.voice or args.transcribe or args.config):
        parser.error("--demo supports text mode and its own configuration")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    try:
        if args.demo:
            with TemporaryDirectory(prefix="jarvis-demo-") as temp:
                cfg = Config(
                    llm=LLMConfig(provider="demo"),
                    embeddings=EmbeddingConfig(provider="demo"),
                    tools=ToolConfig(network=False),
                    path=Path(temp) / "jarvis.toml",
                    state_override=Path(temp) / "data",
                )
                asyncio.run(_run(cfg, args))
        else:
            asyncio.run(_run(load_config(args.config), args))
    except KeyboardInterrupt:
        return 130
    except ExceptionGroup as errors:
        for error in _exceptions(errors):
            print(f"JARVIS: {error}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"JARVIS: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
