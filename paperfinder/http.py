"""Cached, rate-limited HTTP access shared by the search sources.

Each source gets its own client, because each API has its own rate limit (Semantic Scholar:
1 request/second per key). Only transient failures are retried: 429 and 5xx responses, and
network errors.
"""

import asyncio
import logging
import time
from typing import Any

import httpx

from paperfinder.cache import Cache

log = logging.getLogger(__name__)

DEFAULT_ATTEMPTS = 6


class ApiClient:
    def __init__(
        self,
        name: str,
        cache: Cache,
        min_interval: float,
        headers: dict[str, str] | None = None,
        timeout: float = 30.0,
        max_attempts: int = DEFAULT_ATTEMPTS,
        max_delay: float = 60.0,
    ) -> None:
        self.name = name
        self._cache = cache
        self._min_interval = min_interval
        self._client = httpx.AsyncClient(headers=headers or {}, timeout=timeout)
        self._lock = asyncio.Lock()
        self._last_request = 0.0
        # A small budget makes a throttled source fail fast instead of stalling the agent.
        self._max_attempts = max_attempts
        self._max_delay = max_delay

    async def get_json(self, url: str, params: dict[str, Any] | None = None) -> Any:
        return await self._request("GET", url, params=params)

    async def post_json(self, url: str, body: Any, params: dict[str, Any] | None = None) -> Any:
        return await self._request("POST", url, params=params, body=body)

    async def get_text(self, url: str, params: dict[str, Any] | None = None) -> str:
        result: str = await self._request("GET", url, params=params, as_text=True)
        return result

    async def _request(
        self,
        method: str,
        url: str,
        params: dict[str, Any] | None = None,
        body: Any = None,
        as_text: bool = False,
    ) -> Any:
        key = Cache.make_key(self.name, [method, url, params, body])
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        delay = 2.0
        for attempt in range(1, self._max_attempts + 1):
            await self._pace()
            try:
                response = await self._client.request(method, url, params=params, json=body)
            except httpx.TransportError as exc:
                log.warning("%s: network error %s (attempt %d)", self.name, exc, attempt)
            else:
                if response.status_code == 200:
                    value = response.text if as_text else response.json()
                    self._cache.set(key, value)
                    return value
                if response.status_code != 429 and response.status_code < 500:
                    response.raise_for_status()  # 4xx other than 429: our request is wrong
                log.info(
                    "%s: HTTP %d (attempt %d), waiting %.0fs",
                    self.name,
                    response.status_code,
                    attempt,
                    delay,
                )
            if attempt < self._max_attempts:
                await asyncio.sleep(delay)
                delay = min(delay * 2, self._max_delay)
        raise RuntimeError(
            f"{self.name}: request failed after {self._max_attempts} attempts: {url}"
        )

    async def _pace(self) -> None:
        """Space requests at least `min_interval` apart (shared by concurrent callers)."""
        async with self._lock:
            wait = self._last_request + self._min_interval - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_request = time.monotonic()

    async def aclose(self) -> None:
        await self._client.aclose()
