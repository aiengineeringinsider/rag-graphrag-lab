"""Sessions with ownership checks and sliding expiry (Chapter 15)."""

from __future__ import annotations

import secrets
import time
from collections.abc import Callable
from typing import Any


# region book: ch15-sessions-ownership-checks-sliding
class SessionError(Exception):
    pass


class SessionStore:
    def __init__(self, ttl_s: float = 1800, clock: Callable[[], float] = time.time) -> None:
        self.ttl, self.clock = ttl_s, clock
        self.data: dict[str, dict[str, Any]] = {}

    def create(self, user_id: str, tenant_id: str) -> str:
        sid = secrets.token_urlsafe(24)
        self.data[sid] = {
            "user_id": user_id,
            "tenant_id": tenant_id,
            "expires": self.clock() + self.ttl,
            "state": {},
        }
        return sid

    def get(self, sid: str, user_id: str, tenant_id: str) -> dict[str, Any]:
        s = self.data.get(sid)
        if s is None or s["expires"] < self.clock():
            self.data.pop(sid, None)
            raise SessionError("session expired or unknown")
        if s["user_id"] != user_id or s["tenant_id"] != tenant_id:
            raise SessionError("session does not belong to this user")
        s["expires"] = self.clock() + self.ttl  # sliding expiry
        state: dict[str, Any] = s["state"]
        return state

    def delete_user(self, user_id: str) -> int:
        doomed = [sid for sid, s in self.data.items() if s["user_id"] == user_id]
        for sid in doomed:
            del self.data[sid]
        return len(doomed)


# endregion
