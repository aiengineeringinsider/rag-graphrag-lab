"""Estimating what a GraphRAG index build costs.

Every input that varies by corpus and model comes from a pilot run on a sample of
your own chunks. Prices are arguments, not defaults, because they change faster than
any book can.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

PER_MILLION = 1e6


@dataclass(frozen=True)
class PilotStats:
    """Averages measured on a pilot sample (a few hundred chunks is plenty)."""

    prompt_tokens: int  # extraction instructions and examples, per call
    output_tokens: int  # tokens one extraction reply produces
    calls_per_chunk: float  # 1 + gleanings + loop checks, as actually made
    entities_per_chunk: float  # distinct entity mentions per chunk
    merge_fraction: float  # share of entities that need a description summary
    summary_input_tokens: int  # descriptions sent per summary call
    summary_output_tokens: int  # merged description produced
    nodes_per_community: float  # average size over all hierarchy levels
    report_input_tokens: int  # context sent per community report
    report_output_tokens: int  # report length produced


# region book: ch21-cost
def chunk_count(corpus_tokens: int, chunk_size: int = 1200, overlap: int = 100) -> int:
    if corpus_tokens <= chunk_size:
        return 1
    return 1 + math.ceil((corpus_tokens - chunk_size) / (chunk_size - overlap))


def estimate_index_cost(
    corpus_tokens: int,
    pilot: PilotStats,
    *,
    price_in_per_m: float,
    price_out_per_m: float,
    chunk_size: int = 1200,
    overlap: int = 100,
    dedup_ratio: float = 0.5,
) -> dict[str, float]:
    """Calls, tokens and money for extraction, summaries and reports.

    ``dedup_ratio`` is the share of entity mentions that survive merging across
    chunks; measure it on the pilot too. Gleaning calls resend the growing transcript,
    so their input grows with each pass; ``calls_per_chunk`` already counts them.
    """
    chunks = chunk_count(corpus_tokens, chunk_size, overlap)
    per_call_in = pilot.prompt_tokens + chunk_size
    # approximation: call i also resends the i replies before it
    extra = sum(i * pilot.output_tokens for i in range(math.ceil(pilot.calls_per_chunk)))
    extract_in = chunks * (pilot.calls_per_chunk * per_call_in + extra)
    extract_out = chunks * pilot.calls_per_chunk * pilot.output_tokens
    entities = chunks * pilot.entities_per_chunk * dedup_ratio
    summary_calls = entities * pilot.merge_fraction
    summary_in = summary_calls * pilot.summary_input_tokens
    summary_out = summary_calls * pilot.summary_output_tokens
    communities = max(1.0, entities / pilot.nodes_per_community)
    report_in = communities * pilot.report_input_tokens
    report_out = communities * pilot.report_output_tokens
    tokens_in = extract_in + summary_in + report_in
    tokens_out = extract_out + summary_out + report_out
    cost = (tokens_in * price_in_per_m + tokens_out * price_out_per_m) / PER_MILLION
    extract_cost = (
        extract_in * price_in_per_m + extract_out * price_out_per_m
    ) / PER_MILLION
    return {
        "chunks": chunks,
        "llm_calls": chunks * pilot.calls_per_chunk + summary_calls + communities,
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "cost": round(cost, 2),
        "cost_per_1000_chunks": round(cost / chunks * 1000, 2),
        "extraction_share": round(extract_cost / cost, 3) if cost else 0.0,
    }


# endregion
