"""HTTP service: `uvicorn paperfinder.service:app` (or `fastapi run paperfinder/service.py`).

POST /api/find streams Server-Sent Events while the agent works:
  {"type": "step", "node": ..., "trace": [...]}   after each graph step
  {"type": "result", "papers": [...], "recall_estimate": {...}}   at the end
  {"type": "error", "message": ...}
GET / serves a minimal single-page UI.
"""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from paperfinder.agent import Judged
from paperfinder.runtime import open_agent

STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    async with open_agent() as (agent, deps):
        app.state.agent, app.state.deps = agent, deps
        yield


app = FastAPI(title="PaperFinder", lifespan=lifespan)


class FindRequest(BaseModel):
    query: str = Field(min_length=3, max_length=500)


def paper_json(j: Judged) -> dict[str, Any]:
    p = j.paper
    return {
        "title": p.title,
        "year": p.year,
        "venue": p.venue,
        "authors": p.authors[:6],
        "url": p.url or (f"https://doi.org/{p.doi}" if p.doi else None),
        "citations": p.citation_count,
        "score": j.score,
        "labels": j.labels,
        "evidence": j.evidence,
        "summary": j.summary,
        "found_by": sorted({tag.split(":", 1)[0] for tag in p.found_by}),
    }


@app.post("/api/find")
async def find(body: FindRequest, request: Request) -> StreamingResponse:
    agent = request.app.state.agent

    async def events() -> AsyncIterator[str]:
        final: dict[str, Any] = {}
        try:
            async for update in agent.astream(
                {"query": body.query, "trace": []}, stream_mode="updates"
            ):
                for node, delta in update.items():
                    final.update(delta or {})
                    trace = (delta or {}).get("trace") or []
                    yield _sse({"type": "step", "node": node, "trace": trace})
            estimate = final.get("recall_estimate")
            yield _sse(
                {
                    "type": "result",
                    "papers": [paper_json(j) for j in final.get("results", [])],
                    "recall_estimate": asdict(estimate) if estimate else None,
                }
            )
        except Exception as exc:  # noqa: BLE001 - report any failure to the client, then stop
            yield _sse({"type": "error", "message": f"{type(exc).__name__}: {exc}"})

    return StreamingResponse(
        events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
    )


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


def _sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event)}\n\n"
