"""Ebook v2, Chapter 2: ingestion and parsing. No services needed."""

import pytest

from raglab.ingestion.connectors import ticket_to_document
from raglab.ingestion.sync import incremental_sync
from raglab.ingestion.tables import serialize_table


def test_table_rows_repeat_column_names():
    lines = serialize_table(["Days overdue", "Penalty"], [["60", "1.0%"]], "Late payment")
    assert lines[0] == "Late payment. Days overdue: 60; Penalty: 1.0%"
    assert "| Days overdue | Penalty |" in lines[-1]


def test_html_sections_drop_navigation_and_keep_headings():
    pytest.importorskip("bs4")
    from raglab.ingestion.web import html_to_sections

    html = (
        "<html><body><nav>Home | Products</nav><main><h1>Guide</h1>"
        "<h2>Refunds</h2><p>Annual plans refund within 60 days.</p></main>"
        "<footer>(c) Acme</footer></body></html>"
    )
    sections = html_to_sections(html, "https://x.test/guide")
    assert sections[-1].section_path == "Guide > Refunds"
    joined = " ".join(s.text for s in sections)
    assert "60 days" in joined and "Home" not in joined and "Acme" not in joined


def test_ticket_serialization_labels_fields():
    doc_id, text, meta = ticket_to_document(
        {
            "id": 7,
            "subject": "Double billing",
            "status": "open",
            "priority": "high",
            "product": "Pro",
            "description": "Charged twice",
            "updated_at": "2026-12-01",
        }
    )
    assert doc_id == "ticket:7" and meta["source"] == "helpdesk"
    assert "Status: open" in text


class _Doc:
    def __init__(self, id, modified_at, deleted=False):
        self.id, self.modified_at, self.deleted = id, modified_at, deleted


class _State(dict):
    def set(self, k, v):
        self[k] = v

    def due(self, name, every_hours):
        return True


class _Index:
    def __init__(self, ids):
        self.docs = dict.fromkeys(ids, "old")

    def delete_document(self, i):
        self.docs.pop(i, None)

    def upsert_document(self, i, rec):
        self.docs[i] = rec

    def document_ids(self):
        return set(self.docs)


class _Source:
    def __init__(self, changes, live):
        self.changes, self.live = changes, live

    def list_modified_since(self, wm):
        return [d for d in self.changes if d.modified_at > wm]

    def list_all_ids(self):
        return self.live


def test_incremental_sync_upserts_deletes_and_reconciles():
    index = _Index({"a", "b", "gone"})
    source = _Source(
        [_Doc("a", "2026-12-02"), _Doc("b", "2026-12-03", deleted=True)], live=["a", "c"]
    )
    state = _State()
    incremental_sync(source, index, state, parse=lambda d: f"parsed:{d.id}")
    assert index.docs == {"a": "parsed:a"}  # b deleted, "gone" reconciled away
    assert state["watermark"] == "2026-12-03"
