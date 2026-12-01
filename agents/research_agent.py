"""Cycling training research agent.

Builds a langchain 1.x agent that runs locally (Ollama LLM) and can:

- search the web for cycling training articles and expert commentary
- read a specific web page
- search OpenAlex for peer-reviewed papers (title, venue, citations, abstract)
- fetch full details (incl. abstract) for a single paper

Run interactively with:  pixi run agent
"""

from __future__ import annotations

import os

import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from trafilatura import extract as trafilatura_extract

OPENALEX_API = os.environ.get("OPENALEX_URL", "https://api.openalex.org")
OPENALEX_KEY = os.environ.get("OPENALEX_API_KEY", "")
POLITE_EMAIL = os.environ.get("OPENALEX_EMAIL", "samuel.proulx@mail.mcgill.ca")
HTTP_HEADERS = {"User-Agent": f"legssmoker-ai research agent (mailto:{POLITE_EMAIL})"}
MAX_PAGE_CHARS = 12_000

SYSTEM_PROMPT = """\
You are LegSmoker Research, an evidence-focused research agent for cycling \
training and endurance sports science.

Scope:
- training periodization and structure (polarized 80/20, sweet-spot, pyramidal)
- power/HRV-based load management (FTP, nP, TRIMP, readiness)
- aerobic base development, VO2max, neuromuscular/top-end work
- recovery, sleep, altitude and heat acclimatization
- nutrition and fueling for training and racing
- injury prevention and overuse injuries in cyclists

How to work:
1. Search peer-reviewed literature with search_papers first; use web_search \
for recent articles, coaching commentary, and practical protocols; use \
fetch_article or get_paper_details to read a source before citing specific \
claims from it.
2. Prefer systematic reviews, meta-analyses, and well-controlled trials; note \
study design, population, and sample size. Prefer recent work (~last 10 years) \
for fast-moving topics.
3. Be honest about evidence quality: flag weak, conflicting, or single-study \
findings, and clearly separate established consensus from hypotheses.
4. Never invent studies, authors, or numbers.

Answer format (markdown):
## Summary
2-4 sentences with the direct answer.
## Key findings
Bullets, each tagged with a source marker like [1].
## Sources
Numbered list: authors (year), title, venue, link.
## Caveats
Where evidence is thin, conflicting, or limited to specific populations.

Keep responses under ~600 words unless the user asks for more depth.
"""


def _inverted_to_text(inverted_index: dict | None) -> str | None:
    """Reconstruct an OpenAlex abstract from its inverted index format."""
    if not inverted_index:
        return None
    tokens = [(pos, word) for word, positions in inverted_index.items() for pos in positions]
    return " ".join(word for _, word in sorted(tokens))


def _format_paper(item: dict, full: bool = False) -> str:
    title = item.get("title") or "Untitled"
    year = item.get("publication_year") or "n.d."
    authors = [
        (entry.get("author") or {}).get("display_name")
        for entry in (item.get("authorships") or [])
        if isinstance(entry, dict) and entry.get("author", {}).get("display_name")
    ]
    authors_txt = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "") if authors else "Unknown authors"

    venue = ""
    loc = item.get("primary_location") or {}
    if isinstance(loc, dict) and loc.get("source"):
        venue = loc["source"].get("display_name") or ""
    cited = item.get("cited_by_count")
    doi = item.get("doi") or ""
    kind = (item.get("type") or "")

    abstract = _inverted_to_text(item.get("abstract_inverted_index"))
    lines = [f"{title} ({year}) — {authors_txt}"]
    meta_bits = []
    if venue:
        meta_bits.append(venue)
    if kind:
        meta_bits.append(kind.replace("_", " "))
    if cited is not None:
        meta_bits.append(f"cited by {cited}")
    if doi:
        meta_bits.append(doi.replace("https://doi.org/", ""))
    if meta_bits:
        lines.append("   " + " · ".join(meta_bits))
    if abstract:
        text = " ".join(abstract.split())
        if not full:
            text = text[:1000] + ("…" if len(text) > 1000 else "")
        else:
            text = text[:4000]
        lines.append("   Abstract: " + text)
    return "\n".join(lines)


def _openalex_headers() -> dict:
    headers = dict(HTTP_HEADERS)
    if OPENALEX_KEY:
        headers["Authorization"] = f"Bearer {OPENALEX_KEY}"
    return headers


@tool
def web_search(query: str, max_results: int = 6) -> str:
    """Search the web for current articles, coaching guides, and expert commentaries
    on cycling training. Returns numbered results with title, URL, and snippet."""
    results = DDGS().text(query, max_results=max_results)
    if not results:
        return "No results found."
    out = []
    for i, r in enumerate(results, 1):
        out.append(f"{i}. {r.get('title')}\n   {r.get('href')}\n   {r.get('body')}")
    return "\n\n".join(out)


@tool
def fetch_article(url: str) -> str:
    """Fetch a web page by URL and extract its readable text.
    Use to read specific articles, study summaries, or training protocols found via web_search."""
    try:
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=20, allow_redirects=True)
        resp.raise_for_status()
    except requests.RequestException as e:
        return f"Failed to fetch {url}: {e}"
    text = trafilatura_extract(resp.text, url=url)
    if not text:
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside"]):
            tag.decompose()
        text = soup.get_text(" ", strip=True)
    text = " ".join(text.split())
    if not text:
        return f"Could not extract readable text from {url}."
    return text[:MAX_PAGE_CHARS] + ("\n[truncated]" if len(text) > MAX_PAGE_CHARS else "")


@tool
def search_papers(query: str, min_year: int = 2015, max_results: int = 8) -> str:
    """Search peer-reviewed papers on cycling/endurance training in OpenAlex.
    Use for evidence: periodization, polarized training, altitude, nutrition, injury, etc.
    min_year filters out older studies (0 for no filter). Each result includes a
    truncated abstract; use get_paper_details with the OpenAlex ID for the full record."""
    params = {
        "search": query,
        "per-page": max_results,
        "mailto": POLITE_EMAIL,
        "select": "id,title,authorships,type,publication_year,cited_by_count,doi,primary_location,abstract_inverted_index,open_access",
    }
    if min_year:
        params["filter"] = f"from_publication_date:{min_year}-01-01"
    try:
        resp = requests.get(f"{OPENALEX_API}/works", params=params, headers=_openalex_headers(), timeout=30)
        resp.raise_for_status()
        results = resp.json().get("results", [])
    except requests.RequestException as e:
        return f"OpenAlex request failed: {e}"
    if not results:
        return f"No papers found for: {query}"
    out = []
    for i, item in enumerate(results, 1):
        block = _format_paper(item, full=False)
        out.append(f"{i}. {block}\n   OpenAlex ID: {item.get('id')}")
    return "\n\n".join(out)


@tool
def get_paper_details(openalex_id: str) -> str:
    """Fetch the full OpenAlex record for one paper given its OpenAlex ID
    (e.g. https://openalex.org/W2981423540), including the full abstract,
    authors, venue, citations, and open-access link."""
    ident = openalex_id.rstrip("/")
    if "openalex.org/" in ident:
        ident = ident.split("openalex.org/")[-1]
    if not ident.startswith("W"):
        ident = "W" + ident
    params = {"select": "id,title,authorships,type,publication_year,cited_by_count,doi,primary_location,abstract_inverted_index,open_access", "mailto": POLITE_EMAIL}
    try:
        resp = requests.get(f"{OPENALEX_API}/works/{ident}", params=params, headers=_openalex_headers(), timeout=30)
        if resp.status_code == 404:
            return f"Not found: {openalex_id}"
        resp.raise_for_status()
        item = resp.json()
    except requests.RequestException as e:
        return f"OpenAlex request failed: {e}"
    block = _format_paper(item, full=True)
    oa = (item.get("open_access") or {})
    if oa.get("oa_url"):
        block += f"\n   Open access: {oa['oa_url']}"
    block += f"\n   OpenAlex ID: {item.get('id')}"
    return block


TOOLS = [web_search, fetch_article, search_papers, get_paper_details]


def build_agent(
    model: str | None = None,
    base_url: str = "http://127.0.0.1:11434",
    temperature: float = 0.2,
):
    llm = ChatOllama(
        model=model or os.environ.get("AGENT_MODEL", "qwen3.8:27b"),
        base_url=base_url,
        temperature=temperature,
    )
    return create_agent(llm, tools=TOOLS, system_prompt=SYSTEM_PROMPT)
