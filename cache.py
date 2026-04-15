from __future__ import annotations

import hashlib
import json
import time
import os
from typing import Any, Optional

try:
    import redis.asyncio as redis
    _redis_available = True
except ImportError:
    _redis_available = False


class InMemoryCache:
    """Thread-safe in-memory TTL cache with deterministic key generation."""

    def __init__(self, ttl_seconds: int = 3600):
        self._store: dict = {}
        self._ttl = ttl_seconds

    def _make_key(self, proposed_medicines: list, current_medications: list) -> str:
        sorted_proposed = sorted(m.lower().strip() for m in proposed_medicines)
        sorted_current = sorted(m.lower().strip() for m in current_medications)
        key_data = json.dumps(
            {"proposed": sorted_proposed, "current": sorted_current},
            sort_keys=True,
        )
        return hashlib.sha256(key_data.encode()).hexdigest()

    async def get(self, proposed_medicines: list, current_medications: list) -> Optional[Any]:
        key = self._make_key(proposed_medicines, current_medications)
        entry = self._store.get(key)
        if entry is None:
            return None
        data, expiry = entry
        if time.time() < expiry:
            return data
        del self._store[key]
        return None

    async def set(self, proposed_medicines: list, current_medications: list, value: Any) -> None:
        key = self._make_key(proposed_medicines, current_medications)
        self._store[key] = (value, time.time() + self._ttl)

    async def clear(self) -> None:
        self._store.clear()


class RedisCache:
    """Redis-backed cache with deterministic key generation."""

    def __init__(self, url: str, ttl_seconds: int = 3600):
        self._client = redis.from_url(url)
        self._ttl = ttl_seconds

    def _make_key(self, proposed_medicines: list, current_medications: list) -> str:
        sorted_proposed = sorted(m.lower().strip() for m in proposed_medicines)
        sorted_current = sorted(m.lower().strip() for m in current_medications)
        key_data = json.dumps(
            {"proposed": sorted_proposed, "current": sorted_current},
            sort_keys=True,
        )
        return "evodoc:" + hashlib.sha256(key_data.encode()).hexdigest()

    async def get(self, proposed_medicines: list, current_medications: list) -> Optional[Any]:
        key = self._make_key(proposed_medicines, current_medications)
        raw = await self._client.get(key)
        if raw is None:
            return None
        return json.loads(raw)

    async def set(self, proposed_medicines: list, current_medications: list, value: Any) -> None:
        key = self._make_key(proposed_medicines, current_medications)
        await self._client.setex(key, self._ttl, json.dumps(value))

    async def clear(self) -> None:
        async for k in self._client.scan_iter("evodoc:*"):
            await self._client.delete(k)

    async def ping(self) -> None:
        await self._client.ping()


async def build_cache(ttl_seconds: int = 3600) -> Any:
    """
    Build cache instance. Prefers Redis if REDIS_URL is configured and
    redis package is installed. Falls back to in-memory cache silently.
    """
    redis_url = os.getenv("REDIS_URL", "")
    if redis_url and _redis_available:
        try:
            cache = RedisCache(redis_url, ttl_seconds)
            await cache.ping()
            return cache
        except Exception:
            pass
    return InMemoryCache(ttl_seconds)
