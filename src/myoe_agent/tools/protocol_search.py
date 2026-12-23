"""Zero-external-dependency BM25 retriever over curated EMG protocol guidelines."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any

from myoe_agent.config import default_protocol_path

_HEADER_RE = re.compile(r"^##\s+\[([A-Z]+-\d+\.\d+)\]\s+(.+?)\s*$")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")


@dataclass(frozen=True)
class ProtocolPassage:
    """One parsed protocol passage with its strict bracketed ID."""

    id: str
    title: str
    body: str
    tokens: tuple[str, ...]


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer that preserves hyphenated IDs and decimals."""
    raw_tokens = _TOKEN_RE.findall(text.lower())
    expanded: list[str] = []
    for tok in raw_tokens:
        expanded.append(tok)
        if "-" in tok or "_" in tok:
            parts = [p for p in re.split(r"[-_]+", tok) if p]
            if len(parts) > 1:
                expanded.extend(parts)
    return expanded


def load_protocol_passages(path: str | Path | None = None) -> list[ProtocolPassage]:
    """Parse `## [ID] Title` sections from the curated protocol markdown file."""
    protocol_path = Path(path) if path is not None else default_protocol_path()
    text = protocol_path.read_text(encoding="utf-8")

    passages: list[ProtocolPassage] = []
    current_id: str | None = None
    current_title: str | None = None
    current_lines: list[str] = []

    def _flush() -> None:
        if current_id is None or current_title is None:
            return
        body = "\n".join(line.strip() for line in current_lines if line.strip()).strip()
        full_text = f"{current_id} {current_title} {body}"
        passages.append(
            ProtocolPassage(
                id=current_id,
                title=current_title,
                body=body,
                tokens=tuple(_tokenize(full_text)),
            )
        )

    for line in text.splitlines():
        match = _HEADER_RE.match(line.strip())
        if match:
            _flush()
            current_id = match.group(1)
            current_title = match.group(2)
            current_lines = []
        elif current_id is not None:
            current_lines.append(line)
    _flush()
    return passages


class BM25ProtocolIndex:
    """Lightweight Okapi BM25 index over curated EMG protocol passages."""

    def __init__(
        self,
        passages: list[ProtocolPassage],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.passages = list(passages)
        self.k1 = float(k1)
        self.b = float(b)
        self._n_docs = len(self.passages)
        self._doc_lens = [len(p.tokens) for p in self.passages]
        self._avgdl = (sum(self._doc_lens) / self._n_docs) if self._n_docs > 0 else 0.0

        self._term_freqs: list[dict[str, int]] = []
        self._doc_freqs: dict[str, int] = {}
        for passage in self.passages:
            tf: dict[str, int] = {}
            for tok in passage.tokens:
                tf[tok] = tf.get(tok, 0) + 1
            self._term_freqs.append(tf)
            for tok in tf:
                self._doc_freqs[tok] = self._doc_freqs.get(tok, 0) + 1

    @property
    def valid_ids(self) -> set[str]:
        return {p.id for p in self.passages}

    def _idf(self, term: str) -> float:
        df = self._doc_freqs.get(term, 0)
        if df == 0 or self._n_docs == 0:
            return 0.0
        return math.log(1.0 + (self._n_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Return top-k ranked protocol passages with exact IDs and BM25 scores."""
        if not isinstance(query, str) or not query.strip() or self._n_docs == 0:
            return []
        k = max(1, min(int(top_k), self._n_docs))
        query_terms = _tokenize(query)
        if not query_terms:
            return []

        scored: list[tuple[float, int, ProtocolPassage]] = []
        for idx, passage in enumerate(self.passages):
            tf = self._term_freqs[idx]
            dl = self._doc_lens[idx]
            score = 0.0
            for term in query_terms:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf(term)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl if self._avgdl > 0 else 1.0))
                score += idf * (freq * (self.k1 + 1.0)) / denom
            if score > 0.0:
                scored.append((score, idx, passage))

        scored.sort(key=lambda item: (-item[0], item[1]))
        results: list[dict[str, Any]] = []
        for score, _, passage in scored[:k]:
            results.append(
                {
                    "id": passage.id,
                    "title": passage.title,
                    "excerpt": passage.body,
                    "score": round(float(score), 4),
                }
            )
        return results


_DEFAULT_INDEX: BM25ProtocolIndex | None = None


def _get_default_index() -> BM25ProtocolIndex:
    global _DEFAULT_INDEX
    if _DEFAULT_INDEX is None:
        _DEFAULT_INDEX = BM25ProtocolIndex(load_protocol_passages())
    return _DEFAULT_INDEX


def get_valid_protocol_ids(path: str | Path | None = None) -> set[str]:
    """Return the set of valid protocol IDs (e.g., {'SENIAM-1.1', ...})."""
    if path is None:
        return _get_default_index().valid_ids
    return {p.id for p in load_protocol_passages(path)}


def search_emg_protocol(
    query: str,
    top_k: int = 3,
    *,
    path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Search curated EMG fitting and MyoE QA protocols using local BM25."""
    index = _get_default_index() if path is None else BM25ProtocolIndex(load_protocol_passages(path))
    return index.search(query, top_k=top_k)
