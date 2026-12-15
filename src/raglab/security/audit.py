"""A hash-chained, tamper-evident audit log (Chapter 18)."""

from __future__ import annotations

import hashlib
import json
from typing import Any


# region book: ch18-hash-chained-tamper-evident
class AuditLog:
    def __init__(self) -> None:
        self.entries: list[dict[str, Any]] = []

    def append(self, event: dict[str, Any]) -> dict[str, Any]:
        prev = self.entries[-1]["hash"] if self.entries else "0" * 64
        body = {"seq": len(self.entries), "prev": prev, "event": event}
        digest = hashlib.sha256(
            json.dumps(body, sort_keys=True).encode("utf-8")
        ).hexdigest()
        entry = {**body, "hash": digest}
        self.entries.append(entry)
        return entry

    def verify(self) -> int | None:
        """Return the first tampered sequence number, or None if the chain is intact."""
        prev = "0" * 64
        for e in self.entries:
            body = {"seq": e["seq"], "prev": e["prev"], "event": e["event"]}
            digest = hashlib.sha256(
                json.dumps(body, sort_keys=True).encode("utf-8")
            ).hexdigest()
            if e["prev"] != prev or e["hash"] != digest:
                return int(e["seq"])
            prev = e["hash"]
        return None


# endregion
