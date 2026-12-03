"""The paper record shared by every search source, the agent and the evaluation."""

import re
import unicodedata
from dataclasses import dataclass, field


def normalize_title(title: str) -> str:
    """Lowercase ASCII words only, so the same paper from two sources compares equal."""
    folded = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", folded).strip()


@dataclass
class Paper:
    """A candidate paper. Fields are optional because each source returns different subsets."""

    title: str
    abstract: str | None = None
    year: int | None = None
    venue: str | None = None
    authors: list[str] = field(default_factory=list)
    citation_count: int | None = None
    url: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    s2_id: str | None = None  # Semantic Scholar paperId
    corpus_id: int | None = None  # Semantic Scholar CorpusId (used by the benchmarks)
    openalex_id: str | None = None
    # Provenance: which searches found it, and text passages that matched a query.
    found_by: list[str] = field(default_factory=list)
    snippets: list[str] = field(default_factory=list)

    @property
    def key(self) -> str:
        """Identity across sources: DOI, else arXiv ID, else the normalized title."""
        if self.doi:
            return "doi:" + self.doi.lower()
        if self.arxiv_id:
            return "arxiv:" + self.arxiv_id.split("v")[0]
        return "title:" + normalize_title(self.title)

    def merge(self, other: "Paper") -> None:
        """Fill missing fields from `other` (the same paper seen by another source)."""
        for name in (
            "abstract",
            "year",
            "venue",
            "citation_count",
            "url",
            "doi",
            "arxiv_id",
            "s2_id",
            "corpus_id",
            "openalex_id",
        ):
            if getattr(self, name) is None and getattr(other, name) is not None:
                setattr(self, name, getattr(other, name))
        if not self.authors:
            self.authors = other.authors
        self.found_by += [f for f in other.found_by if f not in self.found_by]
        self.snippets += [s for s in other.snippets if s not in self.snippets]


def merge_papers(papers: list[Paper]) -> list[Paper]:
    """De-duplicate by identity, keeping first-seen order and combining fields.

    Titles are compared too, because one source may know a paper's DOI and another only its
    title.
    """
    merged: dict[str, Paper] = {}
    by_title: dict[str, str] = {}
    for paper in papers:
        title_key = normalize_title(paper.title)
        existing_key = paper.key if paper.key in merged else by_title.get(title_key)
        if existing_key:
            merged[existing_key].merge(paper)
        else:
            merged[paper.key] = paper
            by_title[title_key] = paper.key
    return list(merged.values())
