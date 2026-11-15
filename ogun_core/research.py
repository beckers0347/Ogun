"""Web search for build research, standard library only.

When a tool build keeps failing the same way, the builder searches the web for the error before asking the model for
a root-cause diagnosis. This uses DuckDuckGo's HTML endpoint through urllib, so it adds no dependency.
Only builds search (chat never does). Since 2026-11-14 build research is ON by default (owner's choice: builds should
research and execute instead of saying no); OGUN_BUILD_RESEARCH=0 turns it off (the older OGUN_WEB_RESEARCH name works
too). When it is off the diagnosis still runs, only without web findings.
"""
from __future__ import annotations

import html
import os
import re
import urllib.parse
import urllib.request

_RESULT_RE = re.compile(
    r'<a[^>]+class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?class="result__snippet"[^>]*>(.*?)</(?:a|div)>',
    re.S,
)
_TAG_RE = re.compile(r"<[^>]+>")


def web_research_enabled() -> bool:
    """Build research on the web: on unless OGUN_BUILD_RESEARCH (or the older OGUN_WEB_RESEARCH) says 0/false/no/off."""
    value = os.environ.get("OGUN_BUILD_RESEARCH")
    if value is None:
        value = os.environ.get("OGUN_WEB_RESEARCH", "1")
    return value.strip().lower() not in ("0", "false", "no", "off")


def _clean(fragment: str) -> str:
    return html.unescape(_TAG_RE.sub("", fragment or "")).strip()


def _real_url(href: str) -> str:
    """DuckDuckGo wraps result links as //duckduckgo.com/l/?uddg=<url>."""
    if "uddg=" in href:
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(html.unescape(href)).query)
        if qs.get("uddg"):
            return qs["uddg"][0]
    return html.unescape(href)


def parse_results(page: str, max_results: int = 3) -> str:
    out = []
    for href, title, snippet in _RESULT_RE.findall(page or ""):
        out.append(f"- {_clean(title)} ({_real_url(href)}): {_clean(snippet)[:300]}")
        if len(out) >= max_results:
            break
    return "\n".join(out)


def _ddg(query: str, timeout: float) -> str:
    url = "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": query})
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Ogun research)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read(_MAX_PAGE_BYTES).decode("utf-8", errors="replace")


def search_web(query: str, max_results: int = 3, timeout: float = 10.0) -> str:
    """Return up to `max_results` results as text lines. Errors come back as 'Error: ...' (never raised)."""
    if not web_research_enabled():
        return "Error: build research is off (OGUN_BUILD_RESEARCH=0)."
    hits = _collect(query, max_results, timeout)
    return "\n".join(f"- {t} ({u}): {str(sn)[:300]}" for t, u, sn in hits) or "Error: no results."


# ---------------------------------------------------------------------------------------------------------------------
# web_search: the chat tool for real-time information (2026-11-14 overhaul). Standard library only, no browser.
# Sandboxing: it never writes files; it fetches only public http(s) addresses (no localhost, private or link-local
# networks, so a page can't steer it at the user's router or other local services); downloads are capped at 1.5 MB and
# reduced to plain text. OGUN_CHAT_WEB=0 turns it off.
# ---------------------------------------------------------------------------------------------------------------------
_MAX_PAGE_BYTES = 1_500_000

WEB_SEARCH_SCHEMA = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": ("Search the web for current, real-time information (news, prices, recent events, facts you "
                        "are unsure of). Returns the top results (title, address, snippet) and the readable text of "
                        "the best page."),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to search for, as a short search query."},
                "max_results": {"type": "integer", "description": "How many results to list (1-8, default 5)."},
            },
            "required": ["query"],
        },
    },
}


def chat_web_enabled() -> bool:
    return os.environ.get("OGUN_CHAT_WEB", "1").strip().lower() not in ("0", "false", "no", "off")


def _public_http_url(url: str) -> bool:
    import ipaddress
    import socket
    parts = urllib.parse.urlparse(url or "")
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    try:
        infos = socket.getaddrinfo(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80))
    except OSError:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast \
                or ip.is_unspecified:
            return False
    return True


def page_text(url: str, max_chars: int = 3000, timeout: float = 10.0) -> str:
    """Readable text of a public web page ('' when it can't be fetched or isn't HTML/text)."""
    from html.parser import HTMLParser

    if not _public_http_url(url):
        return ""

    class _Text(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.skip, self.parts = 0, []

        def handle_starttag(self, tag, attrs):
            if tag in ("script", "style", "noscript", "svg", "nav", "footer", "header", "form"):
                self.skip += 1

        def handle_endtag(self, tag):
            if tag in ("script", "style", "noscript", "svg", "nav", "footer", "header", "form") and self.skip:
                self.skip -= 1

        def handle_data(self, data):
            if not self.skip and data.strip():
                self.parts.append(data.strip())

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Ogun research)"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if not _public_http_url(resp.geturl()):          # a redirect must not lead into the local network
                return ""
            kind = resp.headers.get("Content-Type", "")
            if "html" not in kind and "text/plain" not in kind:
                return ""
            raw = resp.read(_MAX_PAGE_BYTES).decode(resp.headers.get_content_charset() or "utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        return ""
    if "html" not in kind:
        return " ".join(raw.split())[:max_chars]
    parser = _Text()
    try:
        parser.feed(raw)
    except Exception:  # noqa: BLE001
        pass
    return " ".join(" ".join(parser.parts).split())[:max_chars]


_UA = "Ogun/0.1 (local assistant; web_search tool)"


def _get_json(url: str, timeout: float, headers: dict = None):
    req = urllib.request.Request(url, headers={"User-Agent": _UA, "Accept": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        import json as _json
        return _json.loads(resp.read(_MAX_PAGE_BYTES).decode("utf-8", errors="replace"))


def _brave(query: str, n: int, timeout: float) -> list:
    key = os.environ.get("OGUN_BRAVE_API_KEY", "").strip()
    if not key:
        return []
    d = _get_json("https://api.search.brave.com/res/v1/web/search?" + urllib.parse.urlencode({"q": query, "count": n}),
                  timeout, {"X-Subscription-Token": key})
    return [(r.get("title", ""), r.get("url", ""), _clean(r.get("description", "")))
            for r in (d.get("web") or {}).get("results", [])[:n]]


def _searxng(query: str, n: int, timeout: float) -> list:
    base = os.environ.get("OGUN_SEARXNG_URL", "").strip().rstrip("/")
    if not base:
        return []
    d = _get_json(base + "/search?" + urllib.parse.urlencode({"q": query, "format": "json"}), timeout)
    return [(r.get("title", ""), r.get("url", ""), r.get("content", "")) for r in d.get("results", [])[:n]]


def _duckduckgo_html(query: str, n: int, timeout: float) -> list:
    page = _ddg(query, timeout)
    if "anomaly" in page.lower() and "result__a" not in page:
        return []                     # DuckDuckGo answered with its bot check: no results (never worked around)
    return [(_clean(t), _real_url(h), _clean(sn)) for h, t, sn in re.findall(_RESULT_RE, page)[:n]]


def _official_keyless(query: str, n: int, timeout: float) -> list:
    """DuckDuckGo Instant Answer API + Wikipedia search API: official, keyless, meant for programs."""
    out = []
    try:
        d = _get_json("https://api.duckduckgo.com/?" + urllib.parse.urlencode(
            {"q": query, "format": "json", "no_html": 1, "skip_disambig": 1}), timeout)
        if d.get("AbstractText"):
            out.append((d.get("Heading") or query, d.get("AbstractURL") or "", d["AbstractText"]))
        for t in (d.get("RelatedTopics") or [])[:3]:
            if isinstance(t, dict) and t.get("Text") and t.get("FirstURL"):
                out.append((t["Text"][:80], t["FirstURL"], t["Text"]))
    except Exception:  # noqa: BLE001
        pass
    try:
        d = _get_json("https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(
            {"action": "query", "list": "search", "srsearch": query, "format": "json", "srlimit": n}), timeout)
        for h in d.get("query", {}).get("search", []):
            out.append((h["title"], "https://en.wikipedia.org/wiki/" + urllib.parse.quote(h["title"].replace(" ", "_")),
                        _clean(h.get("snippet", ""))))
    except Exception:  # noqa: BLE001
        pass
    return out


def _collect(query: str, n: int, timeout: float) -> list:
    """[(title, url, snippet)] from the backends in order until there are n (see web_search)."""
    hits, seen = [], set()
    for backend in (_brave, _searxng, _duckduckgo_html, _official_keyless):
        if len(hits) >= n:
            break
        try:
            found = backend(query, n, timeout)
        except Exception:  # noqa: BLE001 - one backend failing never ends the search
            found = []
        for title, url, snippet in found:
            if url and url not in seen and str(url).startswith(("http://", "https://")):
                seen.add(url)
                hits.append((title, url, snippet))
    return hits[:n]


def web_search(query: str, max_results: int = 5, fetch_top: bool = True, timeout: float = 10.0) -> str:
    """Search results plus the text of the best page, as plain text for the model. Never raises, never writes.

    Backends, combined in this order: Brave Search API (OGUN_BRAVE_API_KEY), your own SearXNG (OGUN_SEARXNG_URL),
    DuckDuckGo's results page (its bot check counts as no results), then the official keyless DuckDuckGo Instant
    Answer and Wikipedia APIs. Without a key, current news and prices are often missing: set a key for those."""
    if not chat_web_enabled():
        return "Error: web search is off (OGUN_CHAT_WEB=0)."
    query = " ".join(str(query or "").split())[:300]
    if not query:
        return "Error: empty search query."
    n = max(1, min(int(max_results or 5), 8))
    hits = _collect(query, n, timeout)
    if not hits:
        return "Error: no results (no search backend answered)."
    lines = [f"Results for: {query}"] + [f"- {t} ({u}): {str(sn)[:300]}" for t, u, sn in hits[:n]]
    if fetch_top:
        for _t, u, _s in hits[:2]:
            text = page_text(u, timeout=timeout)
            if len(text) > 200:
                lines.append(f"\nText of {u}:\n{text}")
                break
    return "\n".join(lines)
