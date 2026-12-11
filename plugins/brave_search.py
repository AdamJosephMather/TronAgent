"""Brave Search plugin: web + news search through the Brave Search API.

Key lives in plugins/pluginhelpers/pluginsecrets.py as BRAVE_API_KEY.
Get one at https://api-dashboard.search.brave.com/app/keys

Model-facing functions:

    web_search(query, count=5, freshness=None, country=None, safesearch="moderate") -> str
    news_search(query, count=5, freshness="pw", country=None, safesearch="moderate") -> str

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
