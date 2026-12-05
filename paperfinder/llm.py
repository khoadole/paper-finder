"""Gemini calls with structured (schema-validated) JSON output, caching and token accounting.

This is the only module that talks to the LLM provider. Outputs are validated with Pydantic,
because model JSON is never trusted as-is. Responses are cached by (model, prompt, schema), so
evaluations are reproducible and re-runs cost nothing.
"""

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import TypeVar

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, ValidationError

from paperfinder.cache import Cache

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)
MAX_ATTEMPTS = 3


@dataclass
class Usage:
    calls: int = 0
    cached_calls: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    by_step: dict[str, int] = field(default_factory=dict)  # calls per agent step
    # tokens per step: [prompt, output]; lets cost be split between agent and evaluation
    tokens_by_step: dict[str, list[int]] = field(default_factory=dict)


class LLM:
    def __init__(self, api_key: str, model: str, cache: Cache, concurrency: int = 8) -> None:
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=120_000, retry_options=types.HttpRetryOptions(attempts=4)
            ),
        )
        self.model = model
        self._cache = cache
        self._semaphore = asyncio.Semaphore(concurrency)
        self.usage = Usage()

    async def structured(self, step: str, system: str, prompt: str, schema: type[T]) -> T:
        """Ask for JSON matching `schema`; retry once more if the output does not validate."""
        key = Cache.make_key("llm", [self.model, system, prompt, schema.model_json_schema()])
        cached = self._cache.get(key)
        if cached is not None:
            self.usage.cached_calls += 1
            return schema.model_validate(cached)

        config = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_json_schema=schema.model_json_schema(),
            temperature=0.0,
        )
        last_error: Exception | None = None
        for _ in range(MAX_ATTEMPTS):
            async with self._semaphore:
                try:
                    response = await self._client.aio.models.generate_content(
                        model=self.model, contents=prompt, config=config
                    )
                except genai_errors.APIError as exc:
                    last_error = exc
                    log.warning("%s: LLM API error %s", step, exc)
                    continue
            self._account(step, response.usage_metadata)
            try:
                parsed = schema.model_validate(json.loads(response.text or ""))
            except (json.JSONDecodeError, ValidationError) as exc:
                last_error = exc
                log.warning("%s: invalid structured output, retrying: %s", step, exc)
                continue
            self._cache.set(key, parsed.model_dump(mode="json"))
            return parsed
        raise RuntimeError(f"{step}: no valid LLM output after {MAX_ATTEMPTS} attempts") from (
            last_error
        )

    def _account(self, step: str, meta: types.GenerateContentResponseUsageMetadata | None) -> None:
        self.usage.calls += 1
        self.usage.by_step[step] = self.usage.by_step.get(step, 0) + 1
        if meta:
            prompt = meta.prompt_token_count or 0
            # Thinking tokens are billed as output.
            output = (meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0)
            self.usage.prompt_tokens += prompt
            self.usage.output_tokens += output
            step_tokens = self.usage.tokens_by_step.setdefault(step, [0, 0])
            step_tokens[0] += prompt
            step_tokens[1] += output
