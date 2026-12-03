"""Command line: `python -m paperfinder "description of the papers you want"`."""

import argparse
import asyncio
import logging
import time

from paperfinder.runtime import open_agent


async def run(query: str, top: int) -> None:
    async with open_agent() as (agent, deps):
        started = time.perf_counter()
        state = await agent.ainvoke({"query": query, "trace": []})
        elapsed = time.perf_counter() - started
        for line in state["trace"]:
            print(f"· {line}")
        print()
        for rank, j in enumerate(state["results"][:top], start=1):
            p = j.paper
            print(f"{rank:2d}. [{j.score:.2f}] {p.title} ({p.year or '?'})")
            print(f"    {j.summary}")
            for criterion, quote in j.evidence.items():
                print(f'    - {criterion}: "{quote}"')
        u = deps.llm.usage
        print(
            f"\n{len(state['results'])} relevant papers in {elapsed:.0f}s; LLM calls "
            f"{u.calls} (+{u.cached_calls} cached), tokens {u.prompt_tokens} in / "
            f"{u.output_tokens} out"
        )


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m paperfinder")
    parser.add_argument("query")
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    asyncio.run(run(args.query, args.top))


if __name__ == "__main__":
    main()
