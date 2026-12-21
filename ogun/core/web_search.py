"""Lightweight web search helper shared by Ogun Chat and Ogun Coding Bot.

Lives in ``ogun.core`` so both ``ogun.chat`` and ``ogun.coding`` can import it
without violating Ogun's one-way layer boundary.

Search backend order:
1. ``ddgs`` (DuckDuckGo / metasearch package, if installed)
2. ``duckduckgo_search`` (legacy package name, if installed)
3. Wikipedia MediaWiki Search API (stdlib ``urllib.request`` fallback, zero deps)

All network errors are caught and converted to an empty result list so offline
environments continue to work without failing a turn.
"""

from __future__ import annotations

import html
import json
import re
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_USER_AGENT = "Ogun/0.1 (+https://local.ogun)"


@dataclass(frozen=True)
class WebResult:
    title: str
    url: str
    snippet: str


def _clean_text(text: str) -> str:
    stripped = _HTML_TAG_RE.sub("", text or "")
    return _WS_RE.sub(" ", html.unescape(stripped)).strip()


def _clean_url(url: str) -> str:
    u = (url or "").strip()
    if u.startswith(("http://", "https://")):
        return u
    return ""


def _search_ddgs(query: str, max_results: int, timeout: float) -> list[WebResult]:
    ddgs_cls = None
    try:
        from ddgs import DDGS  # type: ignore[import-not-found]
        ddgs_cls = DDGS
    except ImportError:
        try:
            from duckduckgo_search import DDGS  # type: ignore[import-not-found]
            ddgs_cls = DDGS
        except ImportError:
            return []

    try:
        raw = ddgs_cls(timeout=max(1, int(timeout))).text(query, max_results=max_results)
    except Exception:  # noqa: BLE001 - network / backend failures must never crash Ogun
        return []

    results: list[WebResult] = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        title = _clean_text(str(item.get("title") or ""))
        snippet = _clean_text(str(item.get("body") or item.get("snippet") or ""))
        url = _clean_url(str(item.get("href") or item.get("url") or ""))
        if title or snippet:
            results.append(WebResult(title=title or "(untitled)", url=url, snippet=snippet))
        if len(results) >= max_results:
            break
    return results


def _search_wikipedia(query: str, max_results: int, timeout: float) -> list[WebResult]:
    params = urllib.parse.urlencode({
        "action": "query",
        "list": "search",
        "srsearch": query,
        "format": "json",
        "srlimit": str(max_results),
        "utf8": "1",
    })
    url = f"https://en.wikipedia.org/w/api.php?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:  # noqa: BLE001
        return []

    hits = (payload.get("query") or {}).get("search") or []
    results: list[WebResult] = []
    for hit in hits[:max_results]:
        title = _clean_text(str(hit.get("title") or ""))
        snippet = _clean_text(str(hit.get("snippet") or ""))
        page_url = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}" if title else ""
        if title or snippet:
            results.append(WebResult(title=title, url=page_url, snippet=snippet))
    return results


def search_web(query: str, max_results: int = 5, timeout: float = 10.0) -> list[WebResult]:
    """Search the web and return up to ``max_results`` compact results.

    Never raises on network errors or missing optional packages; returns ``[]``.
    """
    clean = _WS_RE.sub(" ", (query or "")).strip()
    if not clean:
        return []
    limit = max(1, min(int(max_results), 10))
    results = _search_ddgs(clean, limit, timeout)
    if results:
        return results
    return _search_wikipedia(clean, limit, timeout)


def format_results(results: Sequence[WebResult], max_chars: int = 3500) -> str:
    """Format search results into a compact numbered markdown block."""
    if not results:
        return ""
    blocks: list[str] = []
    total = 0
    for idx, r in enumerate(results, 1):
        lines = [f"{idx}. **{r.title}**"]
        if r.snippet:
            lines.append(f"   {r.snippet}")
        if r.url:
            lines.append(f"   Source: {r.url}")
        block = "\n".join(lines)
        if blocks and total + len(block) + 2 > max_chars:
            break
        blocks.append(block)
        total += len(block) + 2
    return "\n\n".join(blocks)[:max_chars]
