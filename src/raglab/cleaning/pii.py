"""PII redaction with Microsoft Presidio, keeping the entity types found."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from raglab.core.optional import optional_import, require

presidio_analyzer = optional_import("presidio_analyzer")
presidio_anonymizer = optional_import("presidio_anonymizer")

ENTITIES = ("PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "IBAN_CODE", "US_SSN")
PLACEHOLDERS = {"DEFAULT": "<PII>", "PERSON": "<PERSON>", "EMAIL_ADDRESS": "<EMAIL>"}


@lru_cache(maxsize=1)
def _engines() -> tuple[Any, Any]:
    analyzer = require(presidio_analyzer, "presidio-analyzer", "nlp").AnalyzerEngine()
    anonymizer = require(presidio_anonymizer, "presidio-anonymizer", "nlp")
    return analyzer, anonymizer.AnonymizerEngine()


# region book: ch03-pii
def redact(text: str, language: str = "en") -> tuple[str, list[str]]:
    """Replace detected entities with typed placeholders; return the types found."""
    analyzer, anonymizer = _engines()
    operator = require(presidio_anonymizer, "presidio-anonymizer", "nlp").entities
    findings = analyzer.analyze(text=text, entities=list(ENTITIES), language=language)
    operators = {
        entity: operator.OperatorConfig("replace", {"new_value": value})
        for entity, value in PLACEHOLDERS.items()
    }
    result = anonymizer.anonymize(text=text, analyzer_results=findings, operators=operators)
    return str(result.text), sorted({f.entity_type for f in findings})


# endregion
