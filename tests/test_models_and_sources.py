from pathlib import Path

from paperfinder.cache import Cache
from paperfinder.models import Paper, merge_papers, normalize_title
from paperfinder.sources import _from_openalex, _from_s2, _parse_arxiv, _rebuild_abstract


def test_normalize_title_ignores_case_accents_and_punctuation() -> None:
    assert normalize_title("PaSa: An LLM Agent — for Search!") == "pasa an llm agent for search"
    assert normalize_title("Café") == "cafe"


def test_paper_key_prefers_doi_then_arxiv_then_title() -> None:
    assert Paper("T", doi="10.1/X").key == "doi:10.1/x"
    assert Paper("T", arxiv_id="2501.10120v2").key == "arxiv:2501.10120"
    assert Paper("The Title").key == "title:the title"


def test_merge_combines_the_same_paper_from_different_sources() -> None:
    from_s2 = Paper("PaSa: An LLM Agent", doi="10.1/pasa", citation_count=5, found_by=["s2"])
    from_openalex = Paper(
        "PaSa: an LLM agent", abstract="We present...", found_by=["openalex"], snippets=["passage"]
    )
    other = Paper("Unrelated paper", found_by=["arxiv"])
    merged = merge_papers([from_s2, from_openalex, other])
    assert len(merged) == 2
    assert merged[0].abstract == "We present..." and merged[0].citation_count == 5
    assert merged[0].found_by == ["s2", "openalex"] and merged[0].snippets == ["passage"]


def test_cache_round_trip(tmp_path: Path) -> None:
    cache = Cache(tmp_path / "c.sqlite")
    key = Cache.make_key("s2", {"q": "a", "n": 1})
    assert cache.get(key) is None
    cache.set(key, {"data": [1, 2]})
    assert Cache(tmp_path / "c.sqlite").get(key) == {"data": [1, 2]}  # persisted
    assert Cache.make_key("s2", {"n": 1, "q": "a"}) == key  # argument order irrelevant


def test_from_s2_maps_ids() -> None:
    paper = _from_s2(
        {
            "paperId": "abc",
            "title": "T",
            "corpusId": 7,
            "year": 2025,
            "externalIds": {"DOI": "10.1/ABC", "ArXiv": "2501.1"},
            "authors": [{"name": "A"}],
        },
        "s2_search:q",
    )
    assert (paper.doi, paper.arxiv_id, paper.corpus_id, paper.authors) == (
        "10.1/abc",
        "2501.1",
        7,
        ["A"],
    )


def test_from_openalex_rebuilds_abstract_and_ids() -> None:
    paper = _from_openalex(
        {
            "id": "https://openalex.org/W1",
            "title": "T",
            "doi": "https://doi.org/10.1/X",
            "publication_year": 2024,
            "abstract_inverted_index": {"world": [1], "hello": [0]},
            "primary_location": {
                "landing_page_url": "https://arxiv.org/abs/2401.00001",
                "source": {"display_name": "arXiv"},
            },
        },
        "openalex_search:q",
    )
    assert (paper.openalex_id, paper.doi, paper.arxiv_id, paper.abstract) == (
        "W1",
        "10.1/x",
        "2401.00001",
        "hello world",
    )
    assert _rebuild_abstract(None) is None


def test_parse_arxiv_atom() -> None:
    xml = """<feed xmlns="http://www.w3.org/2005/Atom"><entry>
      <id>http://arxiv.org/abs/2601.10029v3</id><title>PaperScout:
        An Agent</title><summary> Academic search. </summary>
      <published>2026-01-15T00:00:00Z</published><author><name>A. B.</name></author>
    </entry></feed>"""
    [paper] = _parse_arxiv(xml, "arxiv:q")
    assert (paper.title, paper.arxiv_id, paper.year, paper.authors) == (
        "PaperScout: An Agent",
        "2601.10029",
        2026,
        ["A. B."],
    )
