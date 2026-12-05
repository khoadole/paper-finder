"""Search sources: Semantic Scholar, OpenAlex and arXiv, all mapped to `Paper`.

Each function is one "tool" the agent can use. All of them return `Paper`s tagged with the
search that found them (`found_by`), so the evaluation can attribute every result to a source.
"""

import re
import xml.etree.ElementTree as ET
from typing import Any

from paperfinder.cache import Cache
from paperfinder.config import Settings
from paperfinder.http import ApiClient
from paperfinder.models import Paper

S2_API = "https://api.semanticscholar.org/graph/v1"
S2_FIELDS = "title,abstract,year,venue,authors,citationCount,externalIds,url,corpusId"
OPENALEX_API = "https://api.openalex.org/works"
OPENALEX_SELECT = (
    "id,doi,title,publication_year,abstract_inverted_index,authorships,cited_by_count,"
    "primary_location,ids"
)
ARXIV_API = "https://export.arxiv.org/api/query"
_ATOM = {"a": "http://www.w3.org/2005/Atom"}


class Sources:
    """The agent's search tools. One instance holds the API clients and their rate limits."""

    def __init__(self, settings: Settings, cache: Cache) -> None:
        s2_headers = {"x-api-key": settings.s2_api_key} if settings.s2_api_key else {}
        # 1 request/second per Semantic Scholar key; a margin avoids edge-of-window 429s. The
        # API often throttles even within that limit, so Semantic Scholar is best-effort: few
        # retries, short waits, and the other sources carry the query when it fails.
        self.s2 = ApiClient(
            "s2", cache, min_interval=1.1, headers=s2_headers, max_attempts=3, max_delay=8.0
        )
        oa_headers = (
            {"Authorization": f"Bearer {settings.openalex_api_key}"}
            if settings.openalex_api_key
            else {}
        )
        self.openalex = ApiClient("openalex", cache, min_interval=0.2, headers=oa_headers)
        self.arxiv = ApiClient("arxiv", cache, min_interval=3.0)  # arXiv asks for 1 per 3 s

    # --- Semantic Scholar -------------------------------------------------------------------

    async def s2_search(self, query: str, limit: int = 50, year: str | None = None) -> list[Paper]:
        """Semantic Scholar relevance search over titles and abstracts."""
        params: dict[str, Any] = {"query": query, "limit": limit, "fields": S2_FIELDS}
        if year:
            params["year"] = year  # e.g. "2023-" or "2020-2022"
        body = await self.s2.get_json(f"{S2_API}/paper/search", params)
        return [_from_s2(p, f"s2_search:{query}") for p in body.get("data") or []]

    async def s2_snippet_search(self, query: str, limit: int = 100) -> list[Paper]:
        """Dense search over passages of full text and abstracts (what Find Papers uses)."""
        body = await self.s2.get_json(
            f"{S2_API}/snippet/search", {"query": query, "limit": min(limit, 1000)}
        )
        papers = []
        for match in body.get("data") or []:
            meta = match.get("paper") or {}
            snippet = (match.get("snippet") or {}).get("text")
            papers.append(
                Paper(
                    title=meta.get("title") or "",
                    authors=[
                        a.get("name", a) if isinstance(a, dict) else a
                        for a in meta.get("authors") or []
                    ],
                    corpus_id=meta.get("corpusId"),
                    found_by=[f"s2_snippet:{query}"],
                    snippets=[snippet] if snippet else [],
                )
            )
        return [p for p in papers if p.title]

    async def s2_citations(self, paper_id: str, direction: str, limit: int = 100) -> list[Paper]:
        """Papers citing (`citations`) or cited by (`references`) a paper."""
        if direction not in ("citations", "references"):
            raise ValueError(direction)
        body = await self.s2.get_json(
            f"{S2_API}/paper/{paper_id}/{direction}", {"limit": limit, "fields": S2_FIELDS}
        )
        key = "citingPaper" if direction == "citations" else "citedPaper"
        return [
            _from_s2(item[key], f"s2_{direction}:{paper_id}")
            for item in body.get("data") or []
            if item.get(key) and item[key].get("title")
        ]

    async def s2_batch(self, ids: list[str]) -> list[Paper | None]:
        """Look up up to 500 papers by ID (e.g. "CorpusId:123", "DOI:..."), in order."""
        body = await self.s2.post_json(f"{S2_API}/paper/batch", {"ids": ids}, {"fields": S2_FIELDS})
        return [None if item is None else _from_s2(item, "s2_batch") for item in body]

    # --- OpenAlex -----------------------------------------------------------------------------

    async def openalex_search(
        self, query: str, limit: int = 50, semantic: bool = False, year: str | None = None
    ) -> list[Paper]:
        """OpenAlex keyword search, or its embedding-based semantic search."""
        params: dict[str, Any] = {
            "per_page": min(limit, 50 if semantic else 200),
            "select": OPENALEX_SELECT,
        }
        params["search.semantic" if semantic else "search"] = query
        if year:
            start, _, end = year.partition("-")
            filters = []
            if start:
                filters.append(f"from_publication_date:{start}-01-01")
            if end:
                filters.append(f"to_publication_date:{end}-12-31")
            params["filter"] = ",".join(filters)
        body = await self.openalex.get_json(OPENALEX_API, params)
        tag = "openalex_semantic" if semantic else "openalex_search"
        return [
            _from_openalex(w, f"{tag}:{query}") for w in body.get("results") or [] if w.get("title")
        ]

    async def openalex_author_ids(self, name: str, limit: int = 2) -> list[str]:
        """OpenAlex IDs of the authors best matching a name (most prolific first), since one
        person is often split across several author records."""
        body = await self.openalex.get_json(
            "https://api.openalex.org/authors",
            {"search": name, "per_page": 5, "select": "id,display_name,works_count"},
        )
        last = name.split()[-1].lower() if name.split() else ""
        matches = [a for a in body.get("results") or [] if last in a["display_name"].lower()]
        matches.sort(key=lambda a: -(a.get("works_count") or 0))
        return [a["id"].rsplit("/", 1)[-1] for a in matches[:limit]]

    async def openalex_work_id(self, title: str) -> str | None:
        """The OpenAlex ID of the paper best matching a title or common name."""
        body = await self.openalex.get_json(
            OPENALEX_API, {"search": title, "per_page": 1, "select": "id,title"}
        )
        results = body.get("results") or []
        return results[0]["id"].rsplit("/", 1)[-1] if results else None

    async def openalex_filtered(self, filters: list[str], limit: int = 600) -> list[Paper]:
        """Works matching all OpenAlex filters (e.g. "cites:W1", "author.id:A1|A2"), most
        cited first, reading up to `limit` results (200 per page)."""
        tag = "openalex_filter:" + ",".join(filters)
        papers: list[Paper] = []
        for page in range(1, limit // 200 + 1):
            params = {
                "filter": ",".join(filters),
                "per_page": 200,
                "page": page,
                "sort": "cited_by_count:desc",
                "select": OPENALEX_SELECT,
            }
            body = await self.openalex.get_json(OPENALEX_API, params)
            results = body.get("results") or []
            papers += [_from_openalex(w, tag) for w in results if w.get("title")]
            if len(results) < 200:
                break
        return papers

    # --- arXiv -----------------------------------------------------------------------------------

    async def arxiv_search(self, query: str, limit: int = 30) -> list[Paper]:
        """arXiv search: catches very recent preprints the other indexes may not have yet."""
        terms = " AND ".join(f"all:{w}" for w in re.findall(r"[A-Za-z0-9-]+", query)[:8])
        xml = await self.arxiv.get_text(
            ARXIV_API, {"search_query": terms, "max_results": limit, "sortBy": "relevance"}
        )
        return _parse_arxiv(xml, f"arxiv:{query}")

    async def aclose(self) -> None:
        for client in (self.s2, self.openalex, self.arxiv):
            await client.aclose()


def _from_s2(p: dict[str, Any], found_by: str) -> Paper:
    ids = p.get("externalIds") or {}
    return Paper(
        title=p.get("title") or "",
        abstract=p.get("abstract"),
        year=p.get("year"),
        venue=p.get("venue") or None,
        authors=[a.get("name", "") for a in p.get("authors") or []],
        citation_count=p.get("citationCount"),
        url=p.get("url"),
        doi=(ids.get("DOI") or "").lower() or None,
        arxiv_id=ids.get("ArXiv"),
        s2_id=p.get("paperId"),
        corpus_id=p.get("corpusId") or ids.get("CorpusId"),
        found_by=[found_by],
    )


def _from_openalex(w: dict[str, Any], found_by: str) -> Paper:
    doi = (w.get("doi") or "").removeprefix("https://doi.org/").lower() or None
    arxiv = None
    location = w.get("primary_location") or {}
    landing = location.get("landing_page_url") or ""
    if "arxiv.org/abs/" in landing:
        arxiv = landing.rsplit("/", 1)[-1]
    source = location.get("source") or {}
    return Paper(
        title=w["title"],
        abstract=_rebuild_abstract(w.get("abstract_inverted_index")),
        year=w.get("publication_year"),
        venue=source.get("display_name"),
        authors=[
            a["author"]["display_name"]
            for a in w.get("authorships") or []
            if (a.get("author") or {}).get("display_name")
        ],
        citation_count=w.get("cited_by_count"),
        url=landing or w.get("doi"),
        doi=doi,
        arxiv_id=arxiv,
        openalex_id=w["id"].rsplit("/", 1)[-1],
        found_by=[found_by],
    )


def _rebuild_abstract(index: dict[str, list[int]] | None) -> str | None:
    if not index:
        return None
    words = sorted((pos, word) for word, positions in index.items() for pos in positions)
    return " ".join(word for _, word in words) or None


def _parse_arxiv(xml: str, found_by: str) -> list[Paper]:
    papers = []
    for entry in ET.fromstring(xml).findall("a:entry", _ATOM):
        title = " ".join((entry.findtext("a:title", "", _ATOM)).split())
        if not title:
            continue
        arxiv_id = entry.findtext("a:id", "", _ATOM).rsplit("/abs/", 1)[-1]
        published = entry.findtext("a:published", "", _ATOM)
        papers.append(
            Paper(
                title=title,
                abstract=" ".join(entry.findtext("a:summary", "", _ATOM).split()) or None,
                year=int(published[:4]) if published[:4].isdigit() else None,
                authors=[a.findtext("a:name", "", _ATOM) for a in entry.findall("a:author", _ATOM)],
                url=f"https://arxiv.org/abs/{arxiv_id}",
                arxiv_id=re.sub(r"v\d+$", "", arxiv_id),
                found_by=[found_by],
            )
        )
    return papers
