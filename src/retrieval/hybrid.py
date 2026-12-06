import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from config.config import BM25_B, BM25_K1, DENSE_WEIGHT, FULL_TOP_K, SPARSE_WEIGHT
from src.retrieval.corpus import CorpusChunk, CorpusIndex
from src.retrieval.minilm import MiniLM

TERM = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")


def terms(text: str) -> list[str]:
    return TERM.findall(text.casefold())


def minmax(scores: np.ndarray) -> np.ndarray:
    floor, ceiling = scores.min(), scores.max()
    if ceiling == floor:
        return np.zeros_like(scores)
    return (scores - floor) / (ceiling - floor)


class BM25:
    def __init__(self, chunks: list[CorpusChunk]) -> None:
        self.size = len(chunks)
        frequencies = [Counter(terms(chunk.search_text)) for chunk in chunks]
        lengths = [sum(counts.values()) for counts in frequencies]
        average_length = sum(lengths) / self.size or 1.0
        document_frequency = Counter(term for counts in frequencies for term in counts)
        idf = {
            term: math.log1p((self.size - count + 0.5) / (count + 0.5))
            for term, count in document_frequency.items()
        }
        rows = defaultdict(list)
        weights = defaultdict(list)
        for row, (counts, length) in enumerate(zip(frequencies, lengths)):
            length_factor = BM25_K1 * (1 - BM25_B + BM25_B * length / average_length)
            for term, frequency in counts.items():
                rows[term].append(row)
                weights[term].append(idf[term] * frequency * (BM25_K1 + 1) / (frequency + length_factor))
        self.postings = {
            term: (np.asarray(rows[term], dtype=np.intp), np.asarray(scores, dtype=np.float32))
            for term, scores in weights.items()
        }

    def score(self, query: str, candidate_rows: np.ndarray | None = None) -> np.ndarray:
        scores = np.zeros(self.size if candidate_rows is None else len(candidate_rows), dtype=np.float32)
        for term in dict.fromkeys(terms(query)):
            posting = self.postings.get(term)
            if posting is not None:
                rows, weights = posting
                if candidate_rows is None:
                    scores[rows] += weights
                else:
                    positions = np.searchsorted(rows, candidate_rows)
                    valid = positions < len(rows)
                    matches = valid & (rows[positions.clip(max=len(rows) - 1)] == candidate_rows)
                    scores[matches] += weights[positions[matches]]
        return scores


@dataclass(frozen=True, slots=True)
class SearchHit:
    chunk: CorpusChunk
    bm25: float
    cosine: float
    score: float


class HybridRetriever:
    def __init__(self, index: CorpusIndex, encoder: MiniLM) -> None:
        self.index = index
        self.encoder = encoder
        self.bm25 = BM25(index.chunks)
        self.rows_by_chunk_id = {chunk.chunk_id: row for row, chunk in enumerate(index.chunks)}

    def encode_query(self, query: str) -> np.ndarray:
        return self.encoder.encode([query])[0]

    def search(
        self, query: str, top_k: int = FULL_TOP_K, *,
        candidate_rows: Sequence[int] | None = None, query_vector: np.ndarray | None = None,
    ) -> list[SearchHit]:
        if not query.strip() or top_k < 1:
            raise ValueError("Search requires a nonempty query and positive top_k.")
        rows = None
        if candidate_rows is not None:
            if len(candidate_rows) == 0:
                return []
            rows = np.asarray(sorted(set(candidate_rows)), dtype=np.intp)
            if rows[0] < 0 or rows[-1] >= len(self.index.chunks):
                raise ValueError("Candidate rows must belong to the corpus index.")
        lexical = self.bm25.score(query, rows)
        vectors = self.index.vectors if rows is None else self.index.vectors[rows]
        vector = self.encode_query(query) if query_vector is None else query_vector
        dense = vectors @ vector
        score = SPARSE_WEIGHT * minmax(lexical) + DENSE_WEIGHT * minmax(dense)
        # Corpus rows are sorted by chunk_id, so ties retain the documented order.
        ranked_positions = np.argsort(-score, kind="stable")[:top_k]
        return [
            SearchHit(
                self.index.chunks[position if rows is None else rows[position]],
                float(lexical[position]), float(dense[position]), float(score[position]),
            )
            for position in ranked_positions
        ]
