"""
Transport v1 — CLI.
Reads from stdin, writes to stdout. Brain-agnostic.
"""

import asyncio
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.rule import Rule
from rich.table import Table

from ..brain import Brain
from ..memory import (
    DATA_DIR,
    MEMORY_DB_PATH,
    PROJECTS_DIR,
    get_live_context,
    init_db,
    scan_projects,
)

console = Console()


# ---------------------------------------------------------------------------
# Slash commands
# ---------------------------------------------------------------------------

async def cmd_help(_brain: Brain, _args: str) -> None:
    t = Table(show_header=False, box=None, padding=(0, 2))
    t.add_column(style="bold cyan", no_wrap=True)
    t.add_column(style="white")
    t.add_row("/help",             "Show this menu")
    t.add_row("/context",          "Print current live_context.md")
    t.add_row("/memory",           "Show memory DB stats")
    t.add_row("/projects",         "List project files in data/projects/")
    t.add_row("/ingest <path>",    "Chunk, embed and store a file in the RAG corpus")
    t.add_row("/clear",            "Clear current session turns (does not delete saved sessions)")
    t.add_row("/exit  /quit",      "End session (saves to memory before exiting)")
    console.print(Panel(t, title="[bold blue]Commands[/bold blue]", border_style="blue"))


async def cmd_context(_brain: Brain, _args: str) -> None:
    text = get_live_context()
    if text:
        console.print(Panel(text, title="[bold]live_context.md[/bold]", border_style="dim"))
    else:
        console.print("[yellow]data/live_context.md not found.[/yellow]")


async def cmd_memory(_brain: Brain, _args: str) -> None:
    import sqlite3
    import sqlite_vec

    if not MEMORY_DB_PATH.exists():
        console.print("[yellow]No memory DB found. Start a session first.[/yellow]")
        return

    conn = sqlite3.connect(MEMORY_DB_PATH)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)

    try:
        (sessions,) = conn.execute("SELECT count(*) FROM sessions").fetchone()
    except Exception:
        sessions = "n/a"
    try:
        (chunks,) = conn.execute("SELECT count(*) FROM corpus").fetchone()
    except Exception:
        chunks = "n/a"
    try:
        (projects,) = conn.execute("SELECT count(*) FROM projects").fetchone()
    except Exception:
        projects = "n/a"
    conn.close()

    t = Table(show_header=False, box=None, padding=(0, 2))
    t.add_column(style="bold cyan")
    t.add_column(style="white")
    t.add_row("Saved sessions",      str(sessions))
    t.add_row("Corpus chunks",       str(chunks))
    t.add_row("Tracked projects",    str(projects))
    t.add_row("Current session turns", str(len(_brain.current_session_turns)))
    t.add_row("DB path",             str(MEMORY_DB_PATH))
    console.print(Panel(t, title="[bold blue]Memory[/bold blue]", border_style="blue"))


async def cmd_projects(_brain: Brain, _args: str) -> None:
    names = scan_projects()
    if not names:
        console.print("[yellow]No project files in data/projects/[/yellow]")
        return
    t = Table(show_header=False, box=None, padding=(0, 2))
    t.add_column(style="bold cyan")
    t.add_column(style="dim")
    for name in sorted(names):
        path = PROJECTS_DIR / f"{name}.md"
        size = f"{path.stat().st_size:,} bytes" if path.exists() else "?"
        t.add_row(name, size)
    console.print(Panel(t, title="[bold blue]Projects[/bold blue]", border_style="blue"))


async def cmd_ingest(brain: Brain, args: str) -> None:
    if not args.strip():
        console.print("[red]Usage: /ingest <filepath>[/red]")
        return

    path = Path(args.strip()).expanduser()
    if not path.exists():
        console.print(f"[red]File not found: {path}[/red]")
        return

    from ..memory.corpus import ingest

    try:
        content = path.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        console.print(f"[red]Could not read file: {e}[/red]")
        return

    console.print(f"[dim]Ingesting {path.name} ({len(content):,} chars)...[/dim]")
    try:
        with console.status("[bold blue]Embedding and storing...[/bold blue]"):
            count = await ingest(content, source=path.name, llm_client=brain.llm)
        console.print(f"[green]Stored {count} chunks from '{path.name}' in corpus.[/green]")
    except Exception as e:
        console.print(f"[red]Ingest failed: {e}[/red]")
        console.print("[dim]Is the embedding server running?[/dim]")


async def cmd_clear(brain: Brain, _args: str) -> None:
    count = len(brain.current_session_turns)
    brain.current_session_turns.clear()
    console.print(f"[yellow]Cleared {count} turn(s) from current session.[/yellow]")


_COMMANDS: dict[str, object] = {
    "help":     cmd_help,
    "context":  cmd_context,
    "memory":   cmd_memory,
    "projects": cmd_projects,
    "ingest":   cmd_ingest,
    "clear":    cmd_clear,
}


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------

class CLITransport:
    def __init__(self, brain: Brain) -> None:
        self.brain   = brain
        self.running = True

    async def run(self) -> None:
        console.print(
            Panel.fit(
                "[bold blue]J.A.R.V.I.S.[/bold blue]\n"
                "[dim]Just A Rather Very Intelligent System[/dim]\n"
                "[dim]Type /help for commands  ·  exit or quit to end[/dim]",
                title="Welcome",
            )
        )

        while self.running:
            try:
                user_input = Prompt.ask("[bold green]You[/bold green]").strip()

                if not user_input:
                    continue

                # Exit keywords (also handled by /exit slash command)
                if user_input.lower() in {"exit", "quit", "q"}:
                    await self._shutdown()
                    break

                # Slash commands
                if user_input.startswith("/"):
                    await self._dispatch_command(user_input)
                    continue

                # Normal query — stream response
                await self._stream_response(user_input)

            except KeyboardInterrupt:
                console.print()
                await self._shutdown()
                break
            except Exception as e:
                console.print(f"[red]Error: {e}[/red]")

    async def _dispatch_command(self, raw: str) -> None:
        parts    = raw[1:].split(None, 1)
        name     = parts[0].lower() if parts else ""
        args     = parts[1] if len(parts) > 1 else ""

        if name in {"exit", "quit"}:
            await self._shutdown()
            self.running = False
            return

        handler = _COMMANDS.get(name)
        if handler is None:
            console.print(f"[red]Unknown command: /{name}  (try /help)[/red]")
            return

        await handler(self.brain, args)  # type: ignore[call-arg]

    async def _stream_response(self, user_input: str) -> None:
        console.print(Rule(style="dim blue"))
        console.print("[bold blue]JARVIS[/bold blue]")

        full_response = ""
        first_token   = True

        try:
            async for token in self.brain.think_stream(user_input):
                if first_token:
                    # Start output on same line as header
                    sys.stdout.write("\n")
                    first_token = False
                sys.stdout.write(token)
                sys.stdout.flush()
                full_response += token
        except Exception as e:
            console.print(f"\n[red]Generation error: {e}[/red]")
            return

        if full_response:
            sys.stdout.write("\n")
            sys.stdout.flush()

        console.print(Rule(style="dim blue"))

    async def _shutdown(self) -> None:
        console.print("[dim]Saving session...[/dim]")
        await self.brain.close_session()
        console.print("[yellow]Goodbye.[/yellow]")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

async def main() -> None:
    init_db()
    transport = CLITransport(Brain())
    await transport.run()


if __name__ == "__main__":
    asyncio.run(main())
