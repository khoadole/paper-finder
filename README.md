# PaperFinder

An LLM agent that finds research papers from a plain-language description, built with LangGraph
over public scholarly APIs (Semantic Scholar, OpenAlex, arXiv).

> Work in progress.

## Setup

```bash
uv sync
cp .env.example .env   # add GEMINI_API_KEY and S2_API_KEY
uv run pytest
```
