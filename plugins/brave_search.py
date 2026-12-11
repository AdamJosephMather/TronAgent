"""Brave Search plugin: web + news search through the Brave Search API.

Key lives in plugins/pluginhelpers/pluginsecrets.py as BRAVE_API_KEY.
Get one at https://api-dashboard.search.brave.com/app/keys

Model-facing functions:

    web_search(query, count=5, freshness=None, country=None, safesearch="moderate") -> str
    news_search(query, count=5, freshness="pw", country=None, safesearch="moderate") -> str
    read_url(url, max_chars=4000) -> str

Both return a compact numbered list: title / url / snippet / [source . age].

`freshness`: "pd" (past day), "pw" (past week), "pm" (past month),
"py" (past year), or an explicit range "2025-01-01to2025-06-30".
`country`: two-letter code, e.g. "CA", "US". Results are truncated by design
so they stay cheap to read -- raise `count` (max 20) rather than expecting
whole pages.
"""

import html
import os
import re
import sys
import traceback

import requests

_API = "https://api.search.brave.com/res/v1/{kind}/search"
_TIMEOUT = 20
_MAX_COUNT = 20


def _key() -> str:
    """Read BRAVE_API_KEY from pluginsecrets (tolerates either import style)."""
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from pluginhelpers import pluginsecrets as _ps
        return (getattr(_ps, "BRAVE_API_KEY", "") or "").strip()
    except Exception:
        return ""


def _clean(text, limit: int) -> str:
    """Unescape entities, strip highlight tags, collapse space, truncate."""
    t = html.unescape(str(text or ""))
    t = re.sub(r"<[^>]{1,40}>", "", t)
    t = " ".join(t.split())
    return t if len(t) <= limit else t[: max(0, limit - 3)].rstrip() + "..."


def _source(item) -> str:
    prof = item.get("profile")
    if isinstance(prof, dict):
        return prof.get("long_name") or prof.get("name") or ""
    return ""


def _request(kind, query, count, freshness, country, safesearch):
    """Hit the Brave API. Returns a list of result dicts, or an error string."""
    q = str(query or "").strip()
    if not q:
        return "ERROR: query is empty"
    key = _key()
    if not key:
        return "ERROR: BRAVE_API_KEY not set in plugins/pluginhelpers/pluginsecrets.py"
    try:
        n = max(1, min(int(count or 5), _MAX_COUNT))
    except Exception:
        n = 5
    params = {"q": q, "count": n, "safesearch": safesearch or "moderate"}
    if freshness:
        params["freshness"] = freshness
    if country:
        params["country"] = country
    r = requests.get(
        _API.format(kind=kind),
        params=params,
        headers={"Accept": "application/json", "X-Subscription-Token": key},
        timeout=_TIMEOUT,
    )
    if r.status_code != 200:
        return "ERROR: brave %s search HTTP %s: %s" % (
            kind, r.status_code, _clean(r.text, 300))
    try:
        data = r.json()
    except Exception:
        return "ERROR: brave returned non-JSON: " + _clean(r.text, 200)
    if kind == "news":
        # Brave's news endpoint returns {"type": "news", "results": [...]}
        results = data.get("results") or (data.get("news") or {}).get("results") or []
    else:
        results = (data.get(kind) or {}).get("results") or data.get("results") or []
    if not results:
        return "No %s results for %r." % (kind, q)
    return results


def _format(kind, query, results) -> str:
    lines = ["%s results for %r (%d):" % (kind, query, len(results))]
    for i, item in enumerate(results, 1):
        lines.append("%d. %s" % (i, _clean(item.get("title"), 140)))
        lines.append("   %s" % (item.get("url") or ""))
        snippet = _clean(item.get("description"), 260)
        if snippet:
            lines.append("   %s" % snippet)
        meta = " . ".join(x for x in (_clean(_source(item), 40),
                                      _clean(item.get("age"), 40)) if x)
        if meta:
            lines.append("   [%s]" % meta)
    return "\n".join(lines)
def web_search(query: str, count: int = 5, freshness: str = None,
               country: str = None, safesearch: str = "moderate") -> str:
    """Model-facing: search the web. See module docstring for params."""
    try:
        out = _request("web", query, count, freshness, country, safesearch)
        if isinstance(out, str):
            return out
        return _format("web", query, out)
    except Exception:
        return "ERROR: " + traceback.format_exc()


def news_search(query: str, count: int = 5, freshness: str = "pw",
                country: str = None, safesearch: str = "moderate") -> str:
    """Model-facing: search news. Defaults to the past week."""
    try:
        out = _request("news", query, count, freshness, country, safesearch)
        if isinstance(out, str):
            return out
        return _format("news", query, out)
    except Exception:
        return "ERROR: " + traceback.format_exc()


# ---------------------------------------------------------------- page reading

_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
_HEADERS = {
    "User-Agent": _UA,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-CA,en;q=0.9,en-US;q=0.8",
    "Accept-Encoding": "gzip, deflate",
    "Upgrade-Insecure-Requests": "1",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Sec-Fetch-User": "?1",
}
_TAG_RE = re.compile(r"<[^>]+>")
_JUNK_RE = re.compile(
    r"<(script|style|noscript|svg|iframe|form|nav|footer|header|aside)\b.*?</\1>",
    re.I | re.S,
)


def _beautify(text: str, max_chars: int) -> str:
    """Collapse whitespace, merge fragmented short lines, cap the length."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    out_lines = []
    buf = []

    def flush():
        if buf:
            out_lines.append(" ".join(buf).strip())
            del buf[:]

    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            flush()
            if out_lines and out_lines[-1] != "":
                out_lines.append("")
            continue
        if len(line) < 3:
            continue
        if line.count("|") > 3 or line.count("/") > 6:
            continue
        if len(line) < 22 and not line.endswith((".", "!", "?", ";", ":")):
            buf.append(line)
            continue
        flush()
        out_lines.append(line)
    flush()
    out = "\n".join(out_lines).strip()
    out = re.sub(r"\n{3,}", "\n\n", out)
    if max_chars and len(out) > max_chars:
        out = out[:max_chars].rstrip() + "\n\n[... truncated at %d chars]" % max_chars
    return out


def _extract_trafilatura(html_text: str, url: str):
    try:
        import trafilatura
    except Exception:
        return None, None
    try:
        text = trafilatura.extract(
            html_text, url=url, include_comments=False, include_tables=True,
            favor_recall=True,
        )
    except Exception:
        return None, None
    return None, text


def _extract_bs4(html_text: str):
    try:
        from bs4 import BeautifulSoup
    except Exception:
        return None, None
    soup = None
    for parser in ("lxml", "html.parser"):
        try:
            soup = BeautifulSoup(html_text, parser)
            break
        except Exception:
            soup = None
    if soup is None:
        return None, None
    title = ""
    if soup.title and soup.title.string:
        title = " ".join(soup.title.string.split())
    for tag in soup(["script", "style", "noscript", "svg", "iframe", "form",
                     "nav", "footer", "header", "aside", "button"]):
        tag.decompose()
    body = soup.find("article") or soup.find("main") or soup.body or soup
    try:
        return title, body.get_text("\n")
    except Exception:
        return title, None


def _extract_regex(html_text: str):
    title = ""
    m = re.search(r"<title[^>]*>(.*?)</title>", html_text, re.I | re.S)
    if m:
        title = " ".join(html.unescape(m.group(1)).split())
    text = _JUNK_RE.sub(" ", html_text)
    text = _TAG_RE.sub("\n", text)
    return title, html.unescape(text)


def read_url(url: str, max_chars: int = 4000) -> str:
    """Model-facing: fetch a web page and return clean, readable article text.

    Sends a normal desktop-browser User-Agent so simple bot filters don't trip.
    Extraction: trafilatura -> BeautifulSoup -> regex, best result wins.
    Output is whitespace-normalised, nav/boilerplate stripped, and capped at
    `max_chars` (default 4000) so it stays cheap to keep in context.
    """
    u = str(url or "").strip()
    if not u:
        return "ERROR: url is empty"
    if not u.lower().startswith(("http://", "https://")):
        u = "https://" + u
    try:
        r = requests.get(u, headers=_HEADERS, timeout=25, allow_redirects=True)
    except Exception as e:
        return "ERROR: fetch failed (%s: %s)" % (type(e).__name__, _clean(str(e), 200))
    if r.status_code != 200:
        return "ERROR: HTTP %s for %s\n%s" % (
            r.status_code, r.url, _clean(r.text, 300))
    ctype = (r.headers.get("Content-Type") or "").lower()
    if "pdf" in ctype or u.lower().endswith(".pdf"):
        return "ERROR: %s is a PDF (not supported by read_url)" % u
    if not any(t in ctype for t in ("html", "xml", "text/plain")):
        return "ERROR: unsupported content-type %r for %s" % (ctype, u)

    raw = r.text or ""
    size_kb = len(r.content) / 1024.0

    title, body = _extract_trafilatura(raw, r.url)
    method = "trafilatura"
    if not body or len(body.strip()) < 200:
        t2, b2 = _extract_bs4(raw)
        if b2 and len(b2.strip()) > len((body or "").strip()):
            title, body, method = (t2 or title), b2, "bs4"
    if not body or len(body.strip()) < 80:
        t3, b3 = _extract_regex(raw)
        if b3 and len(b3.strip()) > len((body or "").strip()):
            title, body, method = (t3 or title), b3, "regex"

    text = _beautify(body or "", int(max_chars or 4000))
    if not text:
        return ("No readable text from %s (%s, HTTP 200, %.0f KB). Probably a "
                "JS-only page, a paywall, or bot protection." % (r.url, method, size_kb))
    head = ["URL: %s" % r.url]
    if title:
        head.append("Title: %s" % _clean(title, 160))
    head.append("Fetched: HTTP 200, %.0f KB, via %s, %d chars" % (
        size_kb, method, len(text)))
    return "\n".join(head) + "\n\n" + text
