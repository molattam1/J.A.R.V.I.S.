"""
Transport v1 — CLI.
Reads from stdin, writes to stdout. Brain-agnostic.
"""

import asyncio
import json
import random
import sys
from pathlib import Path

import httpx
from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.styles import Style
from rich.align import Align
from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from ..brain import Brain
from ..config import (
    CONFIG_PATH,
    SETTING_KEYS,
    Config,
    LLMConfig,
    get_setting,
    load_config,
    save_config,
    set_setting,
)
from ..memory import (
    DATA_DIR,
    MEMORY_DB_PATH,
    PROJECTS_DIR,
    get_live_context,
    init_db,
    scan_projects,
    search_corpus,
)

console = Console()

# ---------------------------------------------------------------------------
# Splash art
# ---------------------------------------------------------------------------

_ART = """\
     ██╗ █████╗ ██████╗ ██╗   ██╗██╗███████╗
     ██║██╔══██╗██╔══██╗██║   ██║██║██╔════╝
     ██║███████║██████╔╝██║   ██║██║███████╗
██   ██║██╔══██║██╔══██╗╚██╗ ██╔╝██║╚════██║
╚█████╔╝██║  ██║██║  ██║ ╚████╔╝ ██║███████║
 ╚════╝ ╚═╝  ╚═╝╚═╝  ╚═╝  ╚═══╝  ╚═╝╚══════╝"""

_TAGLINE = "J u s t   A   R a t h e r   V e r y   I n t e l l i g e n t   S y s t e m"
_VERSION = "v0.1.0"

# ---------------------------------------------------------------------------
# Spinner
# ---------------------------------------------------------------------------

_SPIN_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
# Messages cycle every ~3 s (20 frames × 150 ms). Keep them factual.
_SPIN_MSGS = [
    "Accomplishing",
    "Actioning",
    "Actualizing",
    "Architecting",
    "Baking",
    "Beaming",
    "Beboppin'",
    "Befuddling",
    "Billowing",
    "Blanching",
    "Bloviating",
    "Boogieing",
    "Boondoggling",
    "Booping",
    "Bootstrapping",
    "Brewing",
    "Bunning",
    "Burrowing",
    "Calculating",
    "Canoodling",
    "Caramelizing",
    "Cascading",
    "Catapulting",
    "Cerebrating",
    "Channeling",
    "Channelling",
    "Choreographing",
    "Churning",
    "Clauding",
    "Coalescing",
    "Cogitating",
    "Combobulating",
    "Composing",
    "Computing",
    "Concocting",
    "Considering",
    "Contemplating",
    "Cooking",
    "Crafting",
    "Creating",
    "Crunching",
    "Crystallizing",
    "Cultivating",
    "Deciphering",
    "Deliberating",
    "Determining",
    "Dilly-dallying",
    "Discombobulating",
    "Doing",
    "Doodling",
    "Drizzling",
    "Ebbing",
    "Effecting",
    "Elucidating",
    "Embellishing",
    "Enchanting",
    "Envisioning",
    "Evaporating",
    "Fermenting",
    "Fiddle-faddling",
    "Finagling",
    "Flambéing",
    "Flibbertigibbeting",
    "Flowing",
    "Flummoxing",
    "Fluttering",
    "Forging",
    "Forming",
    "Frolicking",
    "Frosting",
    "Gallivanting",
    "Galloping",
    "Garnishing",
    "Generating",
    "Gesticulating",
    "Germinating",
    "Gitifying",
    "Grooving",
    "Gusting",
    "Harmonizing",
    "Hashing",
    "Hatching",
    "Herding",
    "Honking",
    "Hullaballooing",
    "Hyperspacing",
    "Ideating",
    "Imagining",
    "Improvising",
    "Incubating",
    "Inferring",
    "Infusing",
    "Ionizing",
    "Jitterbugging",
    "Julienning",
    "Kneading",
    "Leavening",
    "Levitating",
    "Lollygagging",
    "Manifesting",
    "Marinating",
    "Meandering",
    "Metamorphosing",
    "Misting",
    "Moonwalking",
    "Moseying",
    "Mulling",
    "Mustering",
    "Musing",
    "Nebulizing",
    "Nesting",
    "Newspapering",
    "Noodling",
    "Nucleating",
    "Orbiting",
    "Orchestrating",
    "Osmosing",
    "Perambulating",
    "Percolating",
    "Perusing",
    "Philosophising",
    "Photosynthesizing",
    "Pollinating",
    "Pondering",
    "Pontificating",
    "Pouncing",
    "Precipitating",
    "Prestidigitating",
    "Processing",
    "Proofing",
    "Propagating",
    "Puttering",
    "Puzzling",
    "Quantumizing",
    "Razzle-dazzling",
    "Razzmatazzing",
    "Recombobulating",
    "Reticulating",
    "Roosting",
    "Ruminating",
    "Sautéing",
    "Scampering",
    "Schlepping",
    "Scurrying",
    "Seasoning",
    "Shenaniganing",
    "Shimmying",
    "Simmering",
    "Skedaddling",
    "Sketching",
    "Slithering",
    "Smooshing",
    "Sock-hopping",
    "Spelunking",
    "Spinning",
    "Sprouting",
    "Stewing",
    "Sublimating",
    "Swirling",
    "Swooping",
    "Symbioting",
    "Synthesizing",
    "Tempering",
    "Thinking",
    "Thundering",
    "Tinkering",
    "Tomfoolering",
    "Topsy-turvying",
    "Transfiguring",
    "Transmuting",
    "Twisting",
    "Undulating",
    "Unfurling",
    "Unravelling",
    "Vibing",
    "Waddling",
    "Wandering",
    "Warping",
    "Whatchamacalliting",
    "Whirlpooling",
    "Whirring",
    "Whisking",
    "Wibbling",
    "Working",
    "Wrangling",
    "Zesting",
    "Zigzagging"
]

_SPIN_INTERVAL = 0.15   # seconds per frame
_SPIN_MSG_EVERY = 20    # frames before cycling to next message

# ---------------------------------------------------------------------------
# Slash-command completer
# ---------------------------------------------------------------------------

_CMD_META: dict[str, str] = {
    "help":     "Show all commands",
    "context":  "Print live_context.md",
    "memory":   "Show memory DB stats",
    "projects": "List project files",
    "tools":    "List all available tools",
    "history":  "Show current session turns",
    "search":   "Search knowledge corpus",
    "ingest":   "Embed a file into the corpus",
    "corpus":   "List all ingested sources",
    "forget":   "Remove a corpus source",
    "export":   "Export session to markdown",
    "thinking": "Toggle reasoning stream on/off",
    "config":   "View or change jarvis.toml settings",
    "clear":    "Clear current session turns",
    "exit":     "Save session and exit",
}


# Subcommands exposed per top-level command.
_SUBCOMMANDS: dict[str, list[tuple[str, str]]] = {
    "config": [("set", "Change a setting and save to jarvis.toml")],
}


class _SlashCompleter(Completer):
    """
    Live-filtering completer for slash commands.

    Levels:
      /          → all commands
      /co        → commands starting with "co"  (config, context, corpus)
      /config    → still shows "config" (committed on Tab/Enter)
      /config ·  → subcommands of /config  (set)
      /config s  → subcommands starting with "s"
      /config set ·  → all setting keys
      /config set llm.m  → keys starting with "llm.m"

    Key: we complete only the *current token* (start_position = -len(partial)),
    never the whole buffer.  This keeps prompt_toolkit's complete_while_typing
    anchor correct so the menu stays open as each character is typed.
    """

    def get_completions(self, document, complete_event):  # type: ignore[override]
        text = document.text_before_cursor
        if not text.startswith("/"):
            return

        after_slash    = text[1:]
        tokens         = after_slash.split()
        trailing_space = after_slash.endswith(" ")

        # ── Level 1: completing the command name ─────────────────────────────
        # Condition: no tokens yet, OR exactly one token and no trailing space
        if not tokens or (len(tokens) == 1 and not trailing_space):
            partial = tokens[0].lower() if tokens else ""
            for name in sorted(_CMD_META):
                if name.startswith(partial):
                    yield Completion(
                        name,
                        start_position=-len(partial),
                        display=HTML(f"<ansibrightblue>/{name}</ansibrightblue>"),
                        display_meta=HTML(f"<ansidimgray>{_CMD_META[name]}</ansidimgray>"),
                    )
            return

        cmd  = tokens[0].lower()
        args = tokens[1:]          # tokens after the command word

        # ── Level 2: completing a subcommand ────────────────────────────────
        if cmd in _SUBCOMMANDS:
            subcmds = _SUBCOMMANDS[cmd]

            if not args and trailing_space:
                # "/config " → show all subcommands
                for sub, desc in subcmds:
                    yield Completion(
                        sub, start_position=0,
                        display=HTML(f"<ansibrightblue>{sub}</ansibrightblue>"),
                        display_meta=HTML(f"<ansidimgray>{desc}</ansidimgray>"),
                    )
                return

            if len(args) == 1 and not trailing_space:
                # "/config se" → filter subcommands
                partial_sub = args[0].lower()
                for sub, desc in subcmds:
                    if sub.startswith(partial_sub):
                        yield Completion(
                            sub, start_position=-len(partial_sub),
                            display=HTML(f"<ansibrightblue>{sub}</ansibrightblue>"),
                            display_meta=HTML(f"<ansidimgray>{desc}</ansidimgray>"),
                        )
                return

        # ── Level 3: /config set <key> ──────────────────────────────────────
        if cmd == "config" and args and args[0].lower() == "set":
            if len(args) == 1 and trailing_space:
                # "/config set " → show all setting keys
                for key, desc in SETTING_KEYS:
                    yield Completion(
                        key, start_position=0,
                        display=HTML(f"<ansibrightblue>{key}</ansibrightblue>"),
                        display_meta=HTML(f"<ansidimgray>{desc}</ansidimgray>"),
                    )
                return

            if len(args) == 2 and not trailing_space:
                # "/config set llm.mo" → filter keys
                partial_key = args[1]
                for key, desc in SETTING_KEYS:
                    if key.startswith(partial_key):
                        yield Completion(
                            key, start_position=-len(partial_key),
                            display=HTML(f"<ansibrightblue>{key}</ansibrightblue>"),
                            display_meta=HTML(f"<ansidimgray>{desc}</ansidimgray>"),
                        )
                return


_PROMPT_STYLE = Style.from_dict({
    "prompt":                             "ansicyan bold",
    "":                                   "ansiwhite",
    # Completion dropdown — GitHub dark palette
    "completion-menu":                    "bg:#0d1117 fg:#c9d1d9",
    "completion-menu.completion":         "bg:#0d1117 fg:#c9d1d9",
    "completion-menu.completion.current": "bg:#1f6feb fg:#ffffff bold",
    "completion-menu.meta":               "bg:#0d1117 fg:#6e7681",
    "completion-menu.meta.current":       "bg:#1f6feb fg:#e6edf3",
    "scrollbar.background":               "bg:#161b22",
    "scrollbar.button":                   "bg:#30363d",
})


# ---------------------------------------------------------------------------
# File reader (PDF-aware, binary-safe)
# ---------------------------------------------------------------------------

def _read_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        import fitz
        doc = fitz.open(str(path))
        text = "\n".join(page.get_text() for page in doc)
        doc.close()
        return text
    raw = path.read_bytes()
    if b"\x00" in raw[:8192]:
        raise ValueError(
            f"'{path.name}' appears binary (type '{suffix}' unsupported). "
            "Supported: .pdf and plain-text formats."
        )
    return raw.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Tool args formatter
# ---------------------------------------------------------------------------

def _fmt_args(args: dict) -> str:
    if not args:
        return ""
    parts = []
    for k, v in args.items():
        v_str = json.dumps(v) if not isinstance(v, str) else repr(v)
        parts.append(f"{k}={v_str}")
    return ", ".join(parts)


# ---------------------------------------------------------------------------
# LLM / embed server status check
# ---------------------------------------------------------------------------

async def _check_service(url: str) -> str:
    try:
        async with httpx.AsyncClient(timeout=2.0) as c:
            r = await c.get(url)
            return "[green]online[/green]" if r.status_code < 500 else "[red]error[/red]"
    except Exception:
        return "[red]offline[/red]"


# ---------------------------------------------------------------------------
# Animated splash
# ---------------------------------------------------------------------------

async def _print_splash(brain: Brain, llm_cfg: LLMConfig) -> None:
    console.print()
    console.rule("[bold blue]◈  J.A.R.V.I.S.  ◈[/bold blue]", style="blue")
    console.print()

    for line in _ART.splitlines():
        console.print(Align.center(f"[bold blue]{line}[/bold blue]"))
        await asyncio.sleep(0.04)

    console.print()
    console.print(Align.center(f"[dim]{_TAGLINE}[/dim]"))
    console.print(Align.center(f"[dim]{_VERSION}[/dim]"))
    console.print()
    console.rule(style="dim blue")
    console.print()

    # System status — async checks in parallel
    llm_status, emb_status = await asyncio.gather(
        _check_service(llm_cfg.health_url),
        _check_service(llm_cfg.embed_health_url),
    )

    t = Table(show_header=False, box=None, padding=(0, 4))
    t.add_column(style="dim")
    t.add_column()
    t.add_column(style="dim")
    t.add_column()
    t.add_row("LLM",        llm_status, "Embeddings", emb_status)
    t.add_row("Memory DB",  str(MEMORY_DB_PATH.exists()), "Data dir", str(DATA_DIR))
    console.print(Align.center(t))
    console.print()

    hints = Text(justify="center")
    hints.append("/help", style="bold cyan")
    hints.append("  commands  ·  ", style="dim")
    hints.append("↑↓", style="bold")
    hints.append("  history  ·  ", style="dim")
    hints.append("F2", style="bold")
    hints.append("  toggle thinking  ·  ", style="dim")
    hints.append("exit", style="bold")
    hints.append("  quit", style="dim")
    console.print(hints)
    console.print()
    console.rule(style="dim blue")
    console.print()


# ---------------------------------------------------------------------------
# Slash command handlers
# ---------------------------------------------------------------------------

async def cmd_help(_brain: Brain, _args: str) -> None:
    t = Table(show_header=False, box=None, padding=(0, 2))
    t.add_column(style="bold cyan", no_wrap=True)
    t.add_column(style="white")
    t.add_row("/help",              "Show this menu")
    t.add_row("/context",           "Print live_context.md")
    t.add_row("/memory",            "Show memory DB stats")
    t.add_row("/projects",          "List project files")
    t.add_row("/tools",             "List all available tools")
    t.add_row("/history",           "Show current session turns")
    t.add_row("/search <query>",    "Search knowledge corpus")
    t.add_row("/ingest <path>",     "Embed a file into the knowledge corpus")
    t.add_row("/corpus",            "List all ingested sources")
    t.add_row("/forget <source>",   "Remove a source from the corpus")
    t.add_row("/export [file]",     "Export session to a markdown file")
    t.add_row("/thinking  F2",                "Toggle reasoning text on/off")
    t.add_row("/config",                      "Show current jarvis.toml settings")
    t.add_row("/config set <key> <value>",    "Change a setting and save to jarvis.toml")
    t.add_row("/clear",                       "Clear current session turns")
    t.add_row("/exit  /quit",                 "Save session and exit")
    console.print(Panel(t, title="[bold blue]Commands[/bold blue]", border_style="blue"))
    console.print(
        "[dim]  ↑/↓ history  ·  ←/→ cursor  ·  Ctrl+A/E line start/end  ·  "
        "F2 toggle thinking  ·  Ctrl+C interrupt[/dim]"
    )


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
        console.print("[yellow]No memory DB found.[/yellow]")
        return
    conn = sqlite3.connect(MEMORY_DB_PATH)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    def _count(q: str) -> str:
        try:
            return str(conn.execute(q).fetchone()[0])
        except Exception:
            return "n/a"
    sessions = _count("SELECT count(*) FROM sessions")
    chunks   = _count("SELECT count(*) FROM corpus")
    projects = _count("SELECT count(*) FROM projects")
    conn.close()
    t = Table(show_header=False, box=None, padding=(0, 2))
    t.add_column(style="bold cyan")
    t.add_column(style="white")
    t.add_row("Saved sessions",        sessions)
    t.add_row("Corpus chunks",         chunks)
    t.add_row("Tracked projects",      projects)
    t.add_row("Current session turns", str(len(_brain.current_session_turns)))
    t.add_row("DB path",               str(MEMORY_DB_PATH))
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


async def cmd_tools(_brain: Brain, _args: str) -> None:
    from ..tools import TOOL_SCHEMAS
    t = Table(show_header=True, box=None, padding=(0, 2))
    t.add_column("Tool", style="bold cyan", no_wrap=True)
    t.add_column("Description", style="white")
    for schema in TOOL_SCHEMAS:
        fn = schema["function"]
        desc = fn.get("description", "").split(".")[0]  # first sentence
        t.add_row(fn["name"], desc)
    console.print(Panel(t, title="[bold blue]Available Tools[/bold blue]", border_style="blue"))


async def cmd_history(brain: Brain, _args: str) -> None:
    turns = brain.current_session_turns
    if not turns:
        console.print("[yellow]No turns in current session.[/yellow]")
        return
    for i, t in enumerate(turns, 1):
        ts = t.get("timestamp", "")[:19]
        console.print(f"[dim]{i}. [{ts}][/dim]")
        console.print(f"  [bold cyan]You:[/bold cyan] {t['user'][:120]}")
        preview = t["assistant"][:200].replace("\n", " ")
        console.print(f"  [bold blue]JARVIS:[/bold blue] {preview}")
        console.print()


async def cmd_search(brain: Brain, args: str) -> None:
    query = args.strip()
    if not query:
        console.print("[red]Usage: /search <query>[/red]")
        return
    try:
        with console.status("[bold blue]Searching corpus...[/bold blue]"):
            vecs = await brain.llm.embed([query])
            hits = search_corpus(vecs[0], k=8)
    except Exception as e:
        console.print(f"[red]Search failed: {e}[/red]")
        console.print("[dim]Is the embedding server running?[/dim]")
        return
    if not hits:
        console.print("[yellow]No matches found in corpus.[/yellow]")
        return
    for i, hit in enumerate(hits, 1):
        score = hit.get("score", 0)
        console.print(f"[dim]{i}.[/dim] [cyan]{hit['source']}[/cyan] [dim](score: {score:.3f})[/dim]")
        console.print(f"   {hit['content'][:250].strip()}")
        console.print()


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
        content = _read_file(path)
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


async def cmd_corpus(_brain: Brain, _args: str) -> None:
    import sqlite3
    import sqlite_vec
    if not MEMORY_DB_PATH.exists():
        console.print("[yellow]No memory DB.[/yellow]")
        return
    conn = sqlite3.connect(MEMORY_DB_PATH)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    try:
        rows = conn.execute(
            "SELECT source, count(*) as chunks, min(timestamp) as ingested"
            " FROM corpus GROUP BY source ORDER BY ingested DESC"
        ).fetchall()
    except Exception:
        rows = []
    conn.close()
    if not rows:
        console.print("[yellow]Corpus is empty. Use /ingest to add documents.[/yellow]")
        return
    t = Table(show_header=True, box=None, padding=(0, 2))
    t.add_column("Source", style="bold cyan")
    t.add_column("Chunks", style="white", justify="right")
    t.add_column("Ingested", style="dim")
    for source, chunks, ingested in rows:
        t.add_row(source, str(chunks), ingested[:19] if ingested else "?")
    console.print(Panel(t, title="[bold blue]Corpus[/bold blue]", border_style="blue"))


async def cmd_forget(_brain: Brain, args: str) -> None:
    source = args.strip()
    if not source:
        console.print("[red]Usage: /forget <source name>[/red]")
        return
    import sqlite3
    import sqlite_vec
    conn = sqlite3.connect(MEMORY_DB_PATH)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    try:
        cur = conn.execute("DELETE FROM corpus WHERE source = ?", (source,))
        conn.commit()
        deleted = cur.rowcount
    except Exception as e:
        conn.close()
        console.print(f"[red]Failed: {e}[/red]")
        return
    conn.close()
    if deleted:
        console.print(f"[green]Removed {deleted} chunks for '{source}'.[/green]")
    else:
        console.print(f"[yellow]No chunks found for '{source}'. Check /corpus for exact names.[/yellow]")


async def cmd_export(brain: Brain, args: str) -> None:
    turns = brain.current_session_turns
    if not turns:
        console.print("[yellow]Nothing to export — no turns in current session.[/yellow]")
        return
    from datetime import datetime
    filename = args.strip() or f"jarvis_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    out = Path(filename).expanduser()
    lines = [f"# JARVIS Session — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"]
    for t in turns:
        ts = t.get("timestamp", "")[:19]
        lines.append(f"## [{ts}]\n")
        lines.append(f"**You:** {t['user']}\n")
        lines.append(f"**JARVIS:** {t['assistant']}\n")
    out.write_text("\n".join(lines))
    console.print(f"[green]Session exported to {out}[/green]")


async def cmd_thinking(_brain: Brain, _args: str) -> None:
    # Toggle is intercepted in CLITransport._dispatch_command before reaching here.
    # This stub is unreachable but kept for completeness.
    pass


async def cmd_clear(brain: Brain, _args: str) -> None:
    count = len(brain.current_session_turns)
    brain.current_session_turns.clear()
    console.print(f"[yellow]Cleared {count} turn(s) from current session.[/yellow]")


# cmd_config is handled directly in CLITransport._dispatch_command because it
# needs access to self._cfg (the live Config object).  This stub is here only
# so the generic handler map stays consistent.
async def cmd_config(_brain: Brain, _args: str) -> None:
    pass


_COMMANDS: dict[str, object] = {
    "help":     cmd_help,
    "context":  cmd_context,
    "memory":   cmd_memory,
    "projects": cmd_projects,
    "tools":    cmd_tools,
    "history":  cmd_history,
    "search":   cmd_search,
    "ingest":   cmd_ingest,
    "corpus":   cmd_corpus,
    "forget":   cmd_forget,
    "export":   cmd_export,
    "thinking": cmd_thinking,
    "config":   cmd_config,
    "clear":    cmd_clear,
}


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------

class CLITransport:
    def __init__(self, brain: Brain, cfg: Config | None = None) -> None:
        self.brain          = brain
        self._cfg           = cfg or Config()
        self._llm_cfg       = self._cfg.llm
        self.running        = True
        self._show_thinking = True   # Ctrl+T toggles this

        kb = KeyBindings()

        @kb.add("/")
        def _slash_complete(event: object) -> None:
            """Insert '/' and immediately open the command completion menu."""
            buf = getattr(event, "app").current_buffer  # type: ignore[attr-defined]
            buf.insert_text("/")
            if buf.text.startswith("/"):
                buf.start_completion(select_first=False)

        @kb.add(" ")
        def _space_complete(event: object) -> None:
            """Insert space; reopen menu when inside a slash command."""
            buf = getattr(event, "app").current_buffer  # type: ignore[attr-defined]
            buf.insert_text(" ")
            if buf.text.startswith("/"):
                buf.start_completion(select_first=False)

        @kb.add("f2")
        def _toggle_thinking(event: object) -> None:
            self._show_thinking = not self._show_thinking
            state = "ON" if self._show_thinking else "OFF"

            def _render() -> None:
                # Plain print — Rich console is unreliable inside run_in_terminal
                print(f"\r  Thinking stream: {state}", flush=True)

            getattr(event, "app").run_in_terminal(_render)  # type: ignore[attr-defined]

        history_path = DATA_DIR / ".cli_history"
        history_path.parent.mkdir(parents=True, exist_ok=True)
        self._session: PromptSession = PromptSession(
            history=FileHistory(str(history_path)),
            style=_PROMPT_STYLE,
            enable_history_search=True,
            key_bindings=kb,
            completer=_SlashCompleter(),
            complete_while_typing=True,
        )

    # ── streaming thinking (fake-stream thinking text char-by-char) ──────────

    async def _emit_thinking(self, text: str) -> None:
        """Stream thinking text in dim italic before the response."""
        console.print()
        sys.stdout.write("\033[2m\033[3m")  # dim + italic ANSI
        sys.stdout.flush()
        for char in text:
            sys.stdout.write(char)
            sys.stdout.flush()
            await asyncio.sleep(0.003)
        sys.stdout.write("\033[0m")         # reset
        sys.stdout.flush()
        console.print()
        console.print()

    # ── main response handler ─────────────────────────────────────────────────

    async def _stream_response(self, user_input: str) -> None:
        console.print(Rule(style="dim blue"))
        console.print("[bold blue]JARVIS[/bold blue]")

        # Put brain events on a queue so we can interleave a spinner
        queue: asyncio.Queue = asyncio.Queue()

        async def _producer() -> None:
            try:
                async for ev in self.brain.think_stream(user_input):
                    await queue.put(ev)
            except Exception as exc:
                await queue.put({"e": "error", "msg": str(exc)})
            finally:
                await queue.put(None)

        task = asyncio.create_task(_producer())

        spinner_i      = 0
        spinner_ticks  = 0
        spinner_msg    = random.choice(_SPIN_MSGS)
        spinner_on     = False
        first_token    = True
        had_thinking   = False
        full_response  = ""

        try:
            while True:
                # Poll queue; show spinner while empty
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=_SPIN_INTERVAL)
                except asyncio.TimeoutError:
                    frame = _SPIN_FRAMES[spinner_i % len(_SPIN_FRAMES)]
                    sys.stdout.write(f"\r\033[2m  {frame}  {spinner_msg}...\033[0m")
                    sys.stdout.flush()
                    spinner_i    += 1
                    spinner_ticks += 1
                    if spinner_ticks >= _SPIN_MSG_EVERY:
                        spinner_msg   = random.choice(_SPIN_MSGS)
                        spinner_ticks = 0
                    spinner_on = True
                    continue

                # Received an event — erase spinner line first
                if spinner_on:
                    sys.stdout.write("\r" + " " * 72 + "\r")
                    sys.stdout.flush()
                    spinner_on    = False
                    spinner_i     = 0
                    spinner_ticks = 0
                    spinner_msg   = random.choice(_SPIN_MSGS)

                if event is None:
                    break

                # ── error ────────────────────────────────────────────────
                if isinstance(event, dict) and event.get("e") == "error":
                    console.print(f"\n[red]Generation error: {event['msg']}[/red]")
                    break

                # ── tool status ──────────────────────────────────────────
                if isinstance(event, dict) and event.get("e") == "tool":
                    name     = event.get("name", "?")
                    args_str = _fmt_args(event.get("args", {}))
                    label    = f"{name}({args_str})" if args_str else f"{name}()"
                    console.print(Text(f"⚙  {label}", style="dim"), justify="right")
                    continue

                # ── thinking text ────────────────────────────────────────
                if isinstance(event, dict) and event.get("e") == "think":
                    content = (event.get("content") or "").strip()
                    if content:
                        if self._show_thinking:
                            await self._emit_thinking(content)
                            had_thinking = True
                        # always available for Ctrl+T history (not currently stored,
                        # but could be extended)
                    continue

                # ── text token ───────────────────────────────────────────
                if isinstance(event, str):
                    if first_token:
                        if not had_thinking:
                            sys.stdout.write("\n")
                        first_token = False
                    sys.stdout.write(event)
                    sys.stdout.flush()
                    full_response += event

        finally:
            task.cancel()

        if full_response:
            sys.stdout.write("\n")
            sys.stdout.flush()

        console.print(Rule(style="dim blue"))

    # ── main loop ─────────────────────────────────────────────────────────────

    async def run(self) -> None:
        await _print_splash(self.brain, self._llm_cfg)

        while self.running:
            try:
                user_input = await self._session.prompt_async(
                    HTML("<prompt>You: </prompt>")
                )
                user_input = user_input.strip()

                if not user_input:
                    continue

                if user_input.lower() in {"exit", "quit", "q"}:
                    await self._shutdown()
                    break

                if user_input.startswith("/"):
                    await self._dispatch_command(user_input)
                    continue

                await self._stream_response(user_input)

            except KeyboardInterrupt:
                console.print()
                continue
            except EOFError:
                await self._shutdown()
                break
            except Exception as e:
                console.print(f"[red]Error: {e}[/red]")

    async def _dispatch_command(self, raw: str) -> None:
        parts = raw[1:].split(None, 1)
        name  = parts[0].lower() if parts else ""
        args  = parts[1] if len(parts) > 1 else ""

        if name in {"exit", "quit"}:
            await self._shutdown()
            self.running = False
            return

        # /thinking toggle handled specially so it can access self._show_thinking
        if name == "thinking":
            self._show_thinking = not self._show_thinking
            state = "ON" if self._show_thinking else "OFF"
            console.print(f"[dim]Thinking stream: [bold]{state}[/bold][/dim]", justify="right")
            return

        # /config — needs access to self._cfg
        if name == "config":
            await self._cmd_config(args)
            return

        handler = _COMMANDS.get(name)
        if handler is None:
            console.print(f"[red]Unknown command: /{name}  (try /help)[/red]")
            return

        await handler(self.brain, args)  # type: ignore[call-arg]

    async def _cmd_config(self, args: str) -> None:
        parts = args.strip().split(None, 2)

        # /config set <key> <value>
        if parts and parts[0].lower() == "set":
            if len(parts) < 3:
                console.print("[red]Usage: /config set <key> <value>[/red]")
                console.print("[dim]Run /config to see all keys.[/dim]")
                return
            key, value = parts[1], parts[2]
            try:
                set_setting(self._cfg, key, value)
                save_config(self._cfg)
                console.print(
                    f"[green]Set[/green] [bold]{key}[/bold] = [cyan]{value}[/cyan]  "
                    f"[dim](saved to {CONFIG_PATH.name})[/dim]"
                )
                if key == "llm.mode":
                    console.print(
                        f"[yellow]Restart JARVIS for the mode change to take effect.[/yellow]"
                    )
            except (KeyError, ValueError) as e:
                console.print(f"[red]Error: {e}[/red]")
            return

        # /config  — show current settings
        t = Table(show_header=True, box=None, padding=(0, 2))
        t.add_column("Key",         style="bold cyan",  no_wrap=True)
        t.add_column("Value",       style="white")
        t.add_column("Description", style="dim")
        for key, desc in SETTING_KEYS:
            try:
                val = get_setting(self._cfg, key)
            except KeyError:
                val = "?"
            t.add_row(key, val or "[dim](unset)[/dim]", desc)
        console.print(
            Panel(
                t,
                title=f"[bold blue]Config[/bold blue]  [dim]{CONFIG_PATH}[/dim]",
                border_style="blue",
            )
        )
        console.print("[dim]  /config set <key> <value>  to change a setting[/dim]")

    async def _shutdown(self) -> None:
        console.print("[dim]Saving session...[/dim]")
        await self.brain.close_session()
        console.print("[yellow]Goodbye.[/yellow]")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

async def main() -> None:
    cfg = load_config()
    init_db()

    server_manager = None
    if cfg.llm.mode == "managed":
        from ..server_manager import ServerManager
        server_manager = ServerManager(cfg.llm.managed)
        console.print("[dim]Starting managed servers...[/dim]")
        try:
            await server_manager.start()
            console.print("[green]Managed servers ready.[/green]")
        except Exception as e:
            console.print(f"[yellow]Managed servers failed ({e}). Falling back to connect mode.[/yellow]")
            server_manager = None

    try:
        transport = CLITransport(Brain(cfg.llm), cfg)
        await transport.run()
    finally:
        if server_manager is not None:
            server_manager.stop()


if __name__ == "__main__":
    asyncio.run(main())
