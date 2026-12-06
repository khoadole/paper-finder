"""Which sources found the relevant papers? (no new LLM calls)

    python -m evaluation.source_eval outputs/validation_final.jsonl

For every relevant paper returned on semantic queries: the share each source found, and the
share only that source found (its unique contribution). Citation expansion counts as one source.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

CITATIONS = ("s2_references", "s2_citations")


def source_of(tag: str) -> str:
    name = tag.split(":", 1)[0]
    return "citations" if name in CITATIONS else name


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m evaluation.source_eval")
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.run.read_text().splitlines()]
    papers = [r for row in rows if row.get("type") == "semantic" for r in row["results"]]
    found: Counter[str] = Counter()
    only: Counter[str] = Counter()
    for paper in papers:
        sources = {source_of(t) for t in paper["found_by"]}
        found.update(sources)
        if len(sources) == 1:
            only.update(sources)
    print(f"{len(papers)} relevant papers on semantic queries")
    total = len(papers)
    for source, n in found.most_common():
        print(f"  {source:18s} found {n / total:6.1%}   only source {only[source] / total:6.1%}")


if __name__ == "__main__":
    main()
