"""An idempotent ingestion consumer with a dead-letter topic (Chapter 20)."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass

from raglab.core.optional import optional_import, require

confluent_kafka = optional_import("confluent_kafka")

# region book: ch20-idempotent-ingestion-consumer-dead
VALID_TYPES = {"document.upserted", "document.deleted", "document.acl_changed"}


@dataclass(frozen=True)
class IngestEvent:
    event_id: str
    type: str
    tenant: str
    document_id: str
    content_hash: str = ""


def parse_event(raw: bytes) -> IngestEvent:
    data = json.loads(raw)
    if data.get("type") not in VALID_TYPES:
        raise ValueError(f"unknown event type {data.get('type')!r}")
    return IngestEvent(
        data["event_id"],
        data["type"],
        data["tenant"],
        data["document_id"],
        data.get("content_hash", ""),
    )


class IngestHandler:
    def __init__(
        self,
        apply: Callable[[IngestEvent], None],
        dead_letter: Callable[[bytes, str], None],
        seen: set[tuple[str, str, str]] | None = None,
        max_attempts: int = 3,
    ):
        self.apply, self.dead_letter = apply, dead_letter
        self.seen = set() if seen is None else seen  # use Redis or a table in production
        self.max_attempts = max_attempts

    def handle(self, raw: bytes) -> str:
        try:
            event = parse_event(raw)
        except Exception as exc:
            self.dead_letter(raw, f"unparseable: {exc}")
            return "dead_letter"
        key = (event.document_id, event.type, event.content_hash or event.event_id)
        if key in self.seen:
            return "duplicate"
        for attempt in range(1, self.max_attempts + 1):
            try:
                self.apply(event)
                self.seen.add(key)
                return "applied"
            except Exception as exc:
                error = f"attempt {attempt}: {type(exc).__name__}: {exc}"
        self.dead_letter(raw, error)
        return "dead_letter"


def run_consumer(handler: IngestHandler, brokers: str, topic: str, group: str) -> None:
    kafka = require(confluent_kafka, "confluent-kafka", "workers")
    consumer = kafka.Consumer(
        {
            "bootstrap.servers": brokers,
            "group.id": group,
            "enable.auto.commit": False,
            "auto.offset.reset": "earliest",
        }
    )
    consumer.subscribe([topic])
    try:
        while True:
            msg = consumer.poll(1.0)
            if msg is None or msg.error():
                continue
            handler.handle(msg.value())
            consumer.commit(message=msg, asynchronous=False)  # commit after processing
    finally:
        consumer.close()


# endregion
