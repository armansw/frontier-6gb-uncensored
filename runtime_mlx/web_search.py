"""Lightweight, resilient web search + page extraction for lamq serve."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import datetime
import re
from urllib.parse import urlparse

from bs4 import BeautifulSoup
from ddgs import DDGS
import httpx

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
BACKENDS = ("auto", "bing", "yahoo", "duckduckgo", "wikipedia")
MAX_PAGE_BYTES = 120_000
MAX_EXCERPT_CHARS = 650
FETCH_TIMEOUT = 3.0


def _domain(url: str) -> str:
    host = urlparse(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def _clean_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "nav", "header", "footer", "aside", "form", "iframe"]):
        tag.decompose()
    root = soup.find("article") or soup.find("main") or soup.body or soup
    text = root.get_text(separator=" ", strip=True)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:MAX_EXCERPT_CHARS]


def _fetch_excerpt(url: str) -> str:
    try:
        with httpx.Client(
            timeout=FETCH_TIMEOUT,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"},
        ) as client:
            with client.stream("GET", url) as resp:
                if resp.status_code >= 400:
                    return ""
                ctype = (resp.headers.get("content-type") or "").lower()
                if "html" not in ctype and "text/plain" not in ctype:
                    return ""
                chunks = []
                total = 0
                for chunk in resp.iter_bytes():
                    chunks.append(chunk)
                    total += len(chunk)
                    if total >= MAX_PAGE_BYTES:
                        break
                raw = b"".join(chunks).decode(resp.encoding or "utf-8", errors="ignore")
                return _clean_text(raw)
    except Exception:
        return ""


def search_web(query: str, max_results: int = 5, fetch_pages: int = 3) -> dict:
    query = (query or "").strip()
    max_results = max(1, min(int(max_results or 5), 8))
    fetch_pages = max(0, min(int(fetch_pages or 3), max_results))
    today = datetime.date.today().isoformat()
    if not query:
        return {"query": "", "date": today, "results": []}

    raw_hits: list[dict] = []
    for backend in BACKENDS:
        try:
            hits = DDGS().text(query, max_results=max_results + 3, backend=backend) or []
            good = [h for h in hits if isinstance(h.get("href"), str) and h["href"].startswith(("http://", "https://"))]
            if good:
                raw_hits = good
                break
        except Exception:
            continue

    seen: set[str] = set()
    results: list[dict] = []
    for hit in raw_hits:
        url = (hit.get("href") or "").strip()
        if not url or url in seen:
            continue
        seen.add(url)
        results.append({
            "index": len(results) + 1,
            "title": (hit.get("title") or _domain(url)).strip(),
            "url": url,
            "domain": _domain(url),
            "snippet": re.sub(r"\s+", " ", (hit.get("body") or "")).strip(),
            "excerpt": "",
        })
        if len(results) >= max_results:
            break

    if fetch_pages > 0 and results:
        targets = results[:fetch_pages]
        with ThreadPoolExecutor(max_workers=len(targets)) as pool:
            excerpts = list(pool.map(_fetch_excerpt, [r["url"] for r in targets]))
        for item, excerpt in zip(targets, excerpts):
            item["excerpt"] = excerpt

    return {"query": query, "date": today, "results": results}
