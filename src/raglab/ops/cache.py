"""A shared Redis cache with versioned keys and stampede protection (Chapter 20)."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable
from typing import Any, Protocol

from raglab.core.optional import optional_import, require

redis = optional_import("redis")
logger = logging.getLogger(__name__)
KEY_DIGEST_HEX = 32
SOCKET_TIMEOUT_S = 0.2


class KeyValueClient(Protocol):
    """The subset of the redis-py client the cache uses."""

    def get(self, key: str) -> str | None: ...

    def set(
        self, key: str, value: str, ex: int | None = None, nx: bool = False
    ) -> bool | None: ...

    def delete(self, *keys: str) -> int: ...


def make_redis(url: str) -> KeyValueClient:
    lib = require(redis, "redis", "cache")
    client: KeyValueClient = lib.Redis.from_url(
        url, decode_responses=True, socket_timeout=SOCKET_TIMEOUT_S
    )
    return client


# region book: ch20-shared-redis-cache-versioned
class RedisCache:
    """Cache failures degrade to misses; a down cache must never fail a request."""

    def __init__(
        self,
        client: KeyValueClient,
        namespace: str = "rag",
        default_ttl_s: int = 600,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.r, self.ns, self.ttl, self._sleep = client, namespace, default_ttl_s, sleep

    def key(self, kind: str, tenant: str, version: str, raw: str) -> str:
        digest = hashlib.sha256(raw.encode()).hexdigest()[:KEY_DIGEST_HEX]
        return f"{self.ns}:{kind}:{tenant}:{version}:{digest}"

    def get_json(self, key: str) -> Any:
        try:
            value = self.r.get(key)
        except Exception:  # cache down: behave as a miss
            logger.warning("cache.get_failed", extra={"key": key})
            return None
        return None if value is None else json.loads(value)

    def set_json(self, key: str, value: Any, ttl_s: int | None = None) -> None:
        try:
            self.r.set(key, json.dumps(value), ex=ttl_s or self.ttl)
        except Exception:
            logger.warning("cache.set_failed", extra={"key": key})

    def get_or_compute(
        self,
        key: str,
        compute: Callable[[], Any],
        *,
        lock_ttl_s: int = 10,
        wait_s: float = 2.0,
        poll_s: float = 0.05,
    ) -> Any:
        """Only one caller computes a missing value; the others wait briefly for it."""
        if (hit := self.get_json(key)) is not None:
            return hit
        lock = f"{key}:lock"
        try:
            have_lock = bool(self.r.set(lock, "1", ex=lock_ttl_s, nx=True))
        except Exception:
            have_lock = True  # no Redis: just compute
        if not have_lock:
            deadline = time.monotonic() + wait_s
            while time.monotonic() < deadline:
                self._sleep(poll_s)
                if (hit := self.get_json(key)) is not None:
                    return hit
        value = compute()
        self.set_json(key, value)
        if have_lock:
            try:
                self.r.delete(lock)
            except Exception:
                logger.warning("cache.unlock_failed", extra={"key": lock})
        return value


# endregion
