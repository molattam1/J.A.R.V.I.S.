"""
Tools — Python functions for JARVIS capabilities.
Native Python for internal; MCP for external.
"""

import ast
import asyncio
import html as html_lib
import math
import operator
import os
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

# Captured once at import time (session start)
_SESSION_START_MONO = time.monotonic()
_SESSION_START_DT = datetime.now()

_WEB_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)

# News RSS feeds — tried in parallel; at least 3 are expected to respond
_RSS_FEEDS: list[tuple[str, str]] = [
    ("AP News",       "https://feeds.apnews.com/rss/apf-topnews"),
    ("BBC News",      "http://feeds.bbci.co.uk/news/rss.xml"),
    ("Reuters",       "https://feeds.reuters.com/reuters/topNews"),
    ("CNN",           "http://rss.cnn.com/rss/edition.rss"),
    ("The Guardian",  "https://www.theguardian.com/world/rss"),
    ("NPR",           "https://feeds.npr.org/1001/rss.xml"),
]

# Words that signal a news / current-events query
_NEWS_SIGNALS = frozenset({
    "news", "breaking", "headline", "headlines", "today", "latest", "current",
    "happening", "update", "recent", "trending", "top stories",
    "what's going on", "whats going on",
})

# ---------------------------------------------------------------------------
# Search helpers (private)
# ---------------------------------------------------------------------------

def _strip_html(raw: str) -> str:
    return html_lib.unescape(re.sub(r"<[^>]+>", "", raw)).strip()


_NEWS_FILLER = frozenset({
    "the", "a", "an", "me", "please", "sir", "just", "give", "show",
    "tell", "get", "find", "search", "for", "on", "in", "about", "of",
    "and", "or", "top", "five", "5", "some", "all", "any",
    "pull", "fetch", "return", "list", "what", "is", "are", "do",
    "latest", "breaking", "news", "headline", "headlines", "today",
    "current", "update", "recent", "trending", "happening", "stories",
    "story", "updates",
})


def _is_generic_news_query(query: str) -> bool:
    """
    True only when the query is asking for generic top headlines —
    no meaningful subject/topic beyond the news signal words themselves.
    E.g. "latest breaking news" → True
         "US Iran war latest news" → False  (has subject: US, Iran, war)
    """
    q = query.lower()
    if not any(kw in q for kw in _NEWS_SIGNALS):
        return False
    # Strip signal + filler words; if meaningful words remain → specific topic
    words = re.findall(r'\w+', q)
    meaningful = [w for w in words if w not in _NEWS_FILLER and len(w) > 2]
    return len(meaningful) == 0


async def _fetch_rss(source: str, url: str, client: httpx.AsyncClient) -> list[dict]:
    """Fetch one RSS feed; return list of story dicts."""
    try:
        r = await client.get(url, timeout=8.0)
        if r.status_code != 200:
            return []
        root = ET.fromstring(r.content)
        items: list[dict] = []
        for item in root.findall(".//item")[:8]:
            title = (item.findtext("title") or "").strip()
            desc  = _strip_html(item.findtext("description") or "")
            link  = (item.findtext("link") or "").strip()
            if title and len(title) > 10:
                items.append({"source": source, "title": title,
                               "desc": desc[:220], "link": link})
        return items
    except Exception:
        return []


async def _search_news(query: str, n: int = 5) -> str:
    """Pull live headlines from RSS feeds; return structured output."""
    async with httpx.AsyncClient(
        timeout=10.0,
        follow_redirects=True,
        headers={"User-Agent": "JARVIS/1.0 (RSS reader)"},
    ) as client:
        batches = await asyncio.gather(
            *[_fetch_rss(src, url, client) for src, url in _RSS_FEEDS],
            return_exceptions=True,
        )

    stories: list[dict] = []
    for batch in batches:
        if isinstance(batch, list):
            stories.extend(batch)

    if not stories:
        return ""   # signal to fall back to web search

    # De-duplicate by lowercased 40-char title prefix
    seen: set[str] = set()
    unique: list[dict] = []
    for s in stories:
        key = s["title"].lower()[:40]
        if key not in seen:
            seen.add(key)
            unique.append(s)
        if len(unique) >= n:
            break

    lines = [f"**Live Headlines** — {len(unique)} stories\n"]
    for i, s in enumerate(unique, 1):
        lines.append(f"{i}. [{s['source']}] **{s['title']}**")
        if s["desc"]:
            lines.append(f"   {s['desc']}")
        lines.append("")
    return "\n".join(lines)


async def _ddg_results(query: str, n: int = 8) -> list[dict]:
    """
    DuckDuckGo search via ddgs library (primary), falls back to HTML scrape.
    Returns list of {title, url, snippet}.
    """
    # Primary: ddgs library — trivially simple, no HTML parsing
    try:
        from ddgs import DDGS
        loop = asyncio.get_event_loop()
        raw = await loop.run_in_executor(
            None,
            lambda: list(DDGS().text(query, max_results=n)),
        )
        if raw:
            return [
                {"title": r.get("title", ""), "url": r.get("href", ""), "snippet": r.get("body", "")}
                for r in raw
            ]
    except Exception:
        pass

    # Fallback: SearXNG public JSON API
    try:
        async with httpx.AsyncClient(timeout=10.0, headers={"User-Agent": "Mozilla/5.0"}) as client:
            r = await client.get(
                "https://searx.be/search",
                params={"q": query, "format": "json", "categories": "general"},
            )
            data = r.json()
            results = [
                {"title": x.get("title", ""), "url": x.get("url", ""), "snippet": x.get("content", "")}
                for x in data.get("results", [])[:n]
            ]
            if results:
                return results
    except Exception:
        pass

    # Last resort: DDG HTML scrape
    headers = {"User-Agent": _WEB_UA, "Accept-Language": "en-US,en;q=0.9"}
    try:
        async with httpx.AsyncClient(timeout=12.0, follow_redirects=True, headers=headers) as client:
            r = await client.get("https://html.duckduckgo.com/html/", params={"q": query})
        raw_titles   = re.findall(r'class="result__a"[^>]*>(.*?)</a>', r.text, re.DOTALL)
        raw_snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', r.text, re.DOTALL)
        uddg_raw     = re.findall(r'uddg=([^&"]+)', r.text)
        titles   = [_strip_html(t) for t in raw_titles]
        snippets = [_strip_html(s) for s in raw_snippets]
        urls = [urllib.parse.unquote(u) for u in uddg_raw[::2]]
        results = []
        for i, title in enumerate(titles):
            if not title:
                continue
            url     = urls[i]     if i < len(urls)     else ""
            snippet = snippets[i] if i < len(snippets) else ""
            if url.startswith("http"):
                results.append({"title": title, "url": url, "snippet": snippet})
        return results
    except Exception:
        return []


def _extract_page_text(html_src: str) -> str:
    """
    Extract readable text from an HTML page.
    Prefers <article>/<main> blocks; falls back to <p> tags; last resort: all visible text.
    """
    # Drop non-content tags entirely
    cleaned = re.sub(
        r'<(script|style|nav|footer|header|aside|noscript|iframe)[^>]*>.*?</\1>',
        " ", html_src, flags=re.DOTALL | re.IGNORECASE,
    )

    # Try semantic containers first
    for pat in (r'<article[^>]*>(.*?)</article>', r'<main[^>]*>(.*?)</main>'):
        m = re.search(pat, cleaned, re.DOTALL | re.IGNORECASE)
        if m:
            cleaned = m.group(1)
            break

    # Prefer paragraph tags for clean prose
    paras = re.findall(r'<p[^>]*>(.*?)</p>', cleaned, re.DOTALL | re.IGNORECASE)
    if paras:
        texts = [_strip_html(p) for p in paras if len(_strip_html(p)) > 60]
        if texts:
            return " ".join(texts)[:3500]

    # Fall back to all visible text
    return re.sub(r'\s+', ' ', _strip_html(cleaned)).strip()[:3500]


def _relevance(text: str, query: str) -> float:
    """Fraction of meaningful query words found in text (0.0–1.0)."""
    words = [w for w in re.findall(r'\w+', query.lower()) if len(w) > 3]
    if not words:
        return 1.0
    tl = text.lower()
    return sum(1 for w in words if w in tl) / len(words)


async def _scrape_url(url: str, query: str) -> str | None:
    """
    Fetch a URL and return relevant extracted text.
    Returns None if: blocked (non-200), JS-only page, or content not relevant to query.
    """
    headers = {"User-Agent": _WEB_UA}
    try:
        async with httpx.AsyncClient(timeout=8.0, follow_redirects=True, headers=headers) as client:
            r = await client.get(url)
        if r.status_code != 200:
            return None
        text = _extract_page_text(r.text)
        # Reject if too short (JS-only, paywall, redirect page)
        if len(text) < 150:
            return None
        # Reject if content is not relevant to the query
        if _relevance(text, query) < 0.25:
            return None
        return text
    except Exception:
        return None


async def _search_web(query: str, n: int = 5) -> str:
    """
    DuckDuckGo search + parallel scraping of top results.
    Falls back to DDG snippets if all scraping fails.
    """
    results = await _ddg_results(query)
    if not results:
        return f"No results found for: {query!r}"

    # Scrape top 6 URLs in parallel; skip failures silently
    scrape_jobs = [_scrape_url(r["url"], query) for r in results[:6]]
    scraped = await asyncio.gather(*scrape_jobs, return_exceptions=True)

    output: list[dict] = []
    for result, sc in zip(results[:6], scraped):
        if isinstance(sc, Exception) or not sc:
            # Fall back to DDG snippet if scraping failed
            sc = result.get("snippet") or None
        if sc and len(sc) > 60:
            output.append({
                "title":   result["title"],
                "url":     result["url"],
                "content": sc[:700].strip(),
            })
        if len(output) >= n:
            break

    if not output:
        # Last resort: return raw DDG snippets
        lines = []
        for i, r in enumerate(results[:n], 1):
            lines.append(f"{i}. **{r['title']}**")
            if r.get("snippet"):
                lines.append(f"   {r['snippet']}")
        return "\n\n".join(lines)

    lines: list[str] = []
    for i, item in enumerate(output, 1):
        lines.append(f"{i}. **{item['title']}**")
        lines.append(f"   <{item['url']}>")
        lines.append(f"   {item['content']}")
        lines.append("")
    return "\n".join(lines).strip()


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

async def shell(command: str) -> str:
    """Execute a shell command and return its output."""
    try:
        proc = await asyncio.create_subprocess_shell(
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=os.getcwd(),
        )
        stdout, stderr = await proc.communicate()
        out = stdout.decode().strip()
        err = stderr.decode().strip()
        if proc.returncode != 0:
            return f"Command failed (exit {proc.returncode}):\n{err}"
        return out or "(no output)"
    except Exception as e:
        return f"Shell error: {e}"


async def note(content: str, filename: Optional[str] = None) -> str:
    """Save text content to a note file."""
    if not filename:
        filename = f"note_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    notes_dir = Path(__file__).parent.parent.parent / "data" / "notes"
    notes_dir.mkdir(parents=True, exist_ok=True)
    filepath = notes_dir / filename
    filepath.write_text(content)
    return f"Note saved to {filepath}"


async def stats() -> str:
    """Get current system resource stats (CPU, memory, disk)."""
    try:
        cpu_p = await asyncio.create_subprocess_shell(
            "top -bn1 | grep 'Cpu(s)' | sed 's/.*, *\\([0-9.]*\\)%* id.*/\\1/' | awk '{print 100 - $1}'",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        mem_p = await asyncio.create_subprocess_shell(
            "free | grep Mem | awk '{printf \"%.2f\", $3/$2 * 100.0}'",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        disk_p = await asyncio.create_subprocess_shell(
            "df / | tail -1 | awk '{print $5}'",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        cpu_o, _ = await cpu_p.communicate()
        mem_o, _ = await mem_p.communicate()
        disk_o, _ = await disk_p.communicate()
        return (
            f"CPU Usage:    {cpu_o.decode().strip()}%\n"
            f"Memory Usage: {mem_o.decode().strip()}%\n"
            f"Disk Usage:   {disk_o.decode().strip()}"
        )
    except Exception as e:
        return f"Stats error: {e}"


_GOOGLEBOT_UA = "Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)"


async def web(url: str) -> str:
    """Fetch readable text from a URL. Tries Chrome UA → Googlebot → AMP cache → Wayback → DDG snippet."""
    async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:

        # Strategy 1: Chrome desktop UA
        try:
            resp = await client.get(url, headers={"User-Agent": _WEB_UA,
                "Accept": "text/html,application/xhtml+xml,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9"})
            if resp.status_code == 200:
                text = _extract_page_text(resp.text)
                if len(text) > 200:
                    return text
        except Exception:
            pass

        # Strategy 2: Googlebot UA (many sites whitelist crawlers)
        try:
            resp = await client.get(url, headers={"User-Agent": _GOOGLEBOT_UA, "Accept": "text/html"})
            if resp.status_code == 200:
                text = _extract_page_text(resp.text)
                if len(text) > 200:
                    return text
        except Exception:
            pass

        # Strategy 3: Google AMP cache (works for most news articles)
        try:
            parsed = urllib.parse.urlparse(url)
            amp_domain = parsed.netloc.replace(".", "-")
            amp_url = f"https://{amp_domain}.cdn.ampproject.org/v/s/{parsed.netloc}{parsed.path}"
            resp = await client.get(amp_url, headers={"User-Agent": _WEB_UA})
            if resp.status_code == 200:
                text = _extract_page_text(resp.text)
                if len(text) > 200:
                    return f"[via AMP cache]\n{text}"
        except Exception:
            pass

        # Strategy 4: Wayback Machine snapshot
        try:
            wb = await client.get(
                f"https://archive.org/wayback/available?url={urllib.parse.quote(url, safe='')}",
                timeout=8.0,
            )
            snap = wb.json().get("archived_snapshots", {}).get("closest", {})
            if snap.get("available"):
                resp = await client.get(snap["url"])
                text = _extract_page_text(resp.text)
                if len(text) > 200:
                    return f"[via Wayback Machine — {snap['timestamp'][:8]}]\n{text}"
        except Exception:
            pass

    # Strategy 5: DDG snippet for this URL
    try:
        from ddgs import DDGS
        loop = asyncio.get_event_loop()
        hits = await loop.run_in_executor(None, lambda: list(DDGS().text(f"site:{url}", max_results=1)))
        if hits and hits[0].get("body"):
            return f"[via search snippet — full page blocked]\n{hits[0]['body']}"
    except Exception:
        pass

    return f"Could not fetch {url} — all strategies failed."


async def search(query: str) -> str:
    """
    Web search with smart routing:
    • News / breaking / headlines → live RSS feeds (AP, BBC, Reuters, CNN, Guardian, NPR)
    • Everything else → DuckDuckGo + parallel URL scraping + relevance filtering
    Falls back gracefully at every level.
    """
    if _is_generic_news_query(query):
        # "latest news", "breaking headlines" → pull live RSS feeds
        news = await _search_news(query)
        if news:
            return news
        # RSS failed — fall through to targeted web search
    return await _search_web(query)


async def get_datetime() -> str:
    """Return the current date and time."""
    now = datetime.now()
    return (
        f"Date: {now.strftime('%A, %B %d, %Y')}\n"
        f"Time: {now.strftime('%I:%M:%S %p')}\n"
        f"ISO:  {now.isoformat()}"
    )


async def session_elapsed() -> str:
    """Return how long this JARVIS session has been running."""
    elapsed = int(time.monotonic() - _SESSION_START_MONO)
    h, rem = divmod(elapsed, 3600)
    m, s = divmod(rem, 60)
    started = _SESSION_START_DT.strftime("%I:%M:%S %p")
    if h:
        duration = f"{h}h {m}m {s}s"
    elif m:
        duration = f"{m}m {s}s"
    else:
        duration = f"{s}s"
    return f"Session started at: {started}\nTime elapsed: {duration}"


# Safe math evaluator — AST only, no eval/exec
_SAFE_OPS: dict = {
    ast.Add:      operator.add,
    ast.Sub:      operator.sub,
    ast.Mult:     operator.mul,
    ast.Div:      operator.truediv,
    ast.Pow:      operator.pow,
    ast.Mod:      operator.mod,
    ast.FloorDiv: operator.floordiv,
    ast.USub:     operator.neg,
    ast.UAdd:     lambda x: x,
}
_SAFE_NAMES: dict = {
    "abs": abs, "round": round, "pi": math.pi, "e": math.e,
    "sqrt": math.sqrt, "ceil": math.ceil, "floor": math.floor,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "log": math.log, "log10": math.log10, "log2": math.log2,
    "exp": math.exp, "factorial": math.factorial,
}


def _ast_eval(node: ast.expr) -> Any:
    if isinstance(node, ast.Constant):
        if not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported literal: {node.value!r}")
        return node.value
    if isinstance(node, ast.Name):
        if node.id in _SAFE_NAMES:
            return _SAFE_NAMES[node.id]
        raise ValueError(f"Unknown name: {node.id!r}")
    if isinstance(node, ast.BinOp):
        op = type(node.op)
        if op not in _SAFE_OPS:
            raise ValueError(f"Unsupported operator: {op.__name__}")
        return _SAFE_OPS[op](_ast_eval(node.left), _ast_eval(node.right))
    if isinstance(node, ast.UnaryOp):
        op = type(node.op)
        if op not in _SAFE_OPS:
            raise ValueError(f"Unsupported unary operator: {op.__name__}")
        return _SAFE_OPS[op](_ast_eval(node.operand))
    if isinstance(node, ast.Call):
        func = _ast_eval(node.func)
        if not callable(func):
            raise ValueError(f"Not callable: {func!r}")
        return func(*[_ast_eval(a) for a in node.args])
    raise ValueError(f"Unsupported expression: {type(node).__name__}")


async def calculator(expression: str) -> str:
    """Safely evaluate a mathematical expression."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _ast_eval(tree.body)
        if isinstance(result, float):
            if result == int(result) and abs(result) < 1e15:
                result = int(result)
            else:
                result = round(result, 10)
        return f"{expression} = {result}"
    except ZeroDivisionError:
        return "Error: division by zero"
    except Exception as e:
        return f"Calculator error: {e}"


_WEATHER_CODES: dict[int, str] = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Icy fog", 51: "Light drizzle", 53: "Drizzle", 55: "Heavy drizzle",
    61: "Light rain", 63: "Rain", 65: "Heavy rain", 71: "Light snow", 73: "Snow",
    75: "Heavy snow", 80: "Rain showers", 81: "Heavy showers", 82: "Violent showers",
    95: "Thunderstorm", 96: "Thunderstorm with hail", 99: "Heavy thunderstorm with hail",
}


async def weather(location: str) -> str:
    """Get current weather for a location using Open-Meteo (free, no API key)."""
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            # Step 1: geocode
            geo_resp = await client.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": location, "count": 1},
            )
            geo_data = geo_resp.json().get("results")
            if not geo_data:
                return f"Location not found: {location!r}"
            geo = geo_data[0]

            # Step 2: fetch weather
            wx_resp = await client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude":  geo["latitude"],
                    "longitude": geo["longitude"],
                    "current":   "temperature_2m,apparent_temperature,relative_humidity_2m,"
                                 "wind_speed_10m,wind_direction_10m,weather_code,precipitation,cloud_cover",
                    "wind_speed_unit": "kmh",
                },
            )
            data = wx_resp.json()

        if "current" not in data:
            return "Weather data unavailable."

        c = data["current"]
        code = c.get("weather_code", -1)
        condition = _WEATHER_CODES.get(code, f"Code {code}")
        wind_dirs = ["N","NE","E","SE","S","SW","W","NW"]
        wd = c.get("wind_direction_10m", 0)
        wind_dir_str = wind_dirs[round(wd / 45) % 8]

        return (
            f"Weather in {geo['name']}, {geo.get('country', '')}\n"
            f"Condition:    {condition}\n"
            f"Temperature:  {c.get('temperature_2m')}°C  "
            f"(feels like {c.get('apparent_temperature')}°C)\n"
            f"Humidity:     {c.get('relative_humidity_2m')}%\n"
            f"Wind:         {c.get('wind_speed_10m')} km/h {wind_dir_str}\n"
            f"Precipitation:{c.get('precipitation', 0)} mm\n"
            f"Cloud cover:  {c.get('cloud_cover')}%"
        )
    except Exception as e:
        return f"Weather error: {e}"


async def read_file(path: str) -> str:
    """Read the contents of a local file."""
    try:
        p = Path(path).expanduser().resolve()
        if not p.exists():
            return f"File not found: {path}"
        if not p.is_file():
            return f"Not a regular file: {path}"
        content = p.read_text(errors="replace")
        if len(content) > 20000:
            content = content[:20000] + f"\n\n[truncated — file is {p.stat().st_size:,} bytes total]"
        return content
    except Exception as e:
        return f"Read error: {e}"


async def write_file(path: str, content: str, append: bool = False) -> str:
    """Write (or append) content to a local file."""
    try:
        p = Path(path).expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        if append:
            with p.open("a") as f:
                f.write(content)
            return f"Appended {len(content):,} chars to {p}"
        p.write_text(content)
        return f"Wrote {len(content):,} chars to {p}"
    except Exception as e:
        return f"Write error: {e}"


async def recall(query: str) -> str:
    """Search long-term memory (placeholder — not yet implemented)."""
    return "Long-term recall not yet implemented."


async def session_recall(query: str) -> str:
    """Search current session memory (placeholder — not yet implemented)."""
    return "Session recall not yet implemented."


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

TOOLS: Dict[str, Any] = {
    "shell":           shell,
    "note":            note,
    "stats":           stats,
    "web":             web,
    "search":          search,
    "get_datetime":    get_datetime,
    "session_elapsed": session_elapsed,
    "calculator":      calculator,
    "weather":         weather,
    "read_file":       read_file,
    "write_file":      write_file,
    "recall":          recall,
    "session_recall":  session_recall,
}

TOOL_SCHEMAS: List[dict] = [
    {
        "type": "function",
        "function": {
            "name": "shell",
            "description": (
                "Execute a shell command. Use for: running scripts, file operations, "
                "listing directories, checking processes, git commands, anything terminal."
            ),
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "note",
            "description": "Save text content to a note file in data/notes/.",
            "parameters": {
                "type": "object",
                "properties": {
                    "content":  {"type": "string"},
                    "filename": {"type": "string", "description": "Optional filename"},
                },
                "required": ["content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "stats",
            "description": "Get current system CPU, memory, and disk usage.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web",
            "description": (
                "Fetch the raw content of a specific URL. "
                "Falls back to Wayback Machine if direct access fails."
            ),
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string", "description": "Full URL to fetch"}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": (
                "Search the web and return summaries and snippets. "
                "ALWAYS call this for: breaking news, current events, recent happenings, "
                "sports scores, stock prices, trending topics, anything the user asks you "
                "to 'search', 'google', or 'look up', and any topic requiring information "
                "newer than your training data. Do NOT ask the user for a query — infer "
                "it from context and call this immediately."
            ),
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Search query to run"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_datetime",
            "description": (
                "Get the current date and time. ALWAYS call this when asked about: "
                "today's date, current time, what day it is, the year, the month."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "session_elapsed",
            "description": "Get how long this JARVIS session has been running.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": (
                "Evaluate a mathematical expression safely. ALWAYS call this for any "
                "arithmetic, algebra, or formula. Supports: +,-,*,/,**,%,//,sqrt,sin,cos,"
                "tan,log,log10,log2,exp,abs,round,ceil,floor,factorial,pi,e."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "e.g. '2**32' or 'sqrt(144) + pi'",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "weather",
            "description": (
                "Get current weather for any location. ALWAYS call this when asked "
                "about weather, temperature, or forecast anywhere."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City or location e.g. 'London' or 'Cairo,Egypt'",
                    }
                },
                "required": ["location"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a local file by path.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Absolute or relative file path"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write or append content to a local file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path":    {"type": "string"},
                    "content": {"type": "string"},
                    "append":  {"type": "boolean", "description": "Append instead of overwrite (default false)"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recall",
            "description": "Search long-term memory for information from past JARVIS sessions.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "session_recall",
            "description": "Search current session memory for something mentioned earlier.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
]


async def execute_tool(tool_name: str, **kwargs: Any) -> str:
    """Execute a registered tool by name."""
    fn = TOOLS.get(tool_name)
    if fn is None:
        return f"Unknown tool: {tool_name!r}. Available: {', '.join(TOOLS)}"
    try:
        return await fn(**kwargs)
    except TypeError as e:
        return f"Tool argument error for {tool_name!r}: {e}"
    except Exception as e:
        return f"Tool execution error ({tool_name}): {e}"
