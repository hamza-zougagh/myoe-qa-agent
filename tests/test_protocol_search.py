"""Offline unit tests for the local BM25 EMG protocol retriever."""
from __future__ import annotations

from myoe_agent.tools.protocol_search import get_valid_protocol_ids, search_emg_protocol

EXPECTED_PROTOCOL_IDS = {
    "SENIAM-1.1",
    "SENIAM-1.2",
    "SENIAM-2.1",
    "SENIAM-2.2",
    "SENIAM-2.3",
    "FIT-1.1",
    "FIT-1.2",
    "FIT-2.1",
    "FIT-2.2",
    "MYOE-1.1",
    "MYOE-1.2",
    "MYOE-2.1",
    "MYOE-2.2",
    "MYOE-3.1",
}


def test_valid_protocol_ids_complete():
    ids = get_valid_protocol_ids()
    assert ids == EXPECTED_PROTOCOL_IDS
    assert len(ids) == 14


def test_bm25_ranks_detached_electrode_and_normalization():
    hits = search_emg_protocol("detached flatlined electrode channel_dropout", top_k=3)
    assert len(hits) == 3
    ids = [h["id"] for h in hits]
    assert "SENIAM-1.2" in ids[:2]
    assert all(h["score"] > 0 for h in hits)
    assert all(set(h.keys()) == {"id", "title", "excerpt", "score"} for h in hits)


def test_bm25_ranks_global_rms_normalization_sensitivity():
    hits = search_emg_protocol("global window RMS normalization macro-F1 spike dropout", top_k=3)
    assert hits
    assert hits[0]["id"] == "MYOE-1.1"


def test_bm25_ranks_streaming_defaults():
    hits = search_emg_protocol("ContinuousPredictor logit_ema smoothing_alpha min_dwell jitter", top_k=3)
    assert hits
    assert hits[0]["id"] == "MYOE-3.1"


def test_bm25_handles_empty_and_punctuation_queries():
    assert search_emg_protocol("") == []
    assert search_emg_protocol("   ") == []
    assert search_emg_protocol("!!! ??? ---") == []
    assert search_emg_protocol("zzzznonexistenttokenxyz") == []
