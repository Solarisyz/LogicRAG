from dataclasses import asdict, dataclass, field

import numpy as np

from config.config import CACHE_TOP_J
from src.retrieval.corpus import CorpusChunk
from src.retrieval.hybrid import HybridRetriever, SearchHit


@dataclass(frozen=True, slots=True)
class RecallEvent:
    full_search: int
    step_id: str
    node_id: str | None
    rank: int


@dataclass(slots=True)
class RecallRecord:
    chunk: CorpusChunk
    first_full_search: int
    events: list[RecallEvent] = field(default_factory=list)


class RecallStore:
    """Archive the evidence and ordered full-search occurrences for one question."""

    def __init__(self) -> None:
        self.records: dict[str, RecallRecord] = {}

    def remember(
        self, hits: list[SearchHit], full_search: int, step_id: str, node_id: str | None,
    ) -> None:
        for rank, hit in enumerate(hits, 1):
            chunk_id = hit.chunk.chunk_id
            if chunk_id not in self.records:
                self.records[chunk_id] = RecallRecord(hit.chunk, full_search)
            self.records[chunk_id].events.append(RecallEvent(full_search, step_id, node_id, rank))

    def trace(self) -> list[dict]:
        return [
            {
                "chunk_id": record.chunk.chunk_id,
                "first_full_search": record.first_full_search,
                "retrieval_events": [asdict(event) for event in record.events],
            }
            for record in self.records.values()
        ]


@dataclass(frozen=True, slots=True)
class CacheEntry:
    chunk_id: str
    vector_row: int


class RecallCache:
    """Index previously recalled chunks by row in the shared full-corpus index."""

    def __init__(self, retriever: HybridRetriever) -> None:
        self.retriever = retriever
        self.entries: dict[str, CacheEntry] = {}

    def remember(self, hits: list[SearchHit]) -> None:
        for hit in hits:
            chunk_id = hit.chunk.chunk_id
            if chunk_id not in self.entries:
                self.entries[chunk_id] = CacheEntry(chunk_id, self.retriever.rows_by_chunk_id[chunk_id])

    def search(self, query: str, query_vector: np.ndarray) -> list[SearchHit]:
        return self.retriever.search(
            query, top_k=CACHE_TOP_J,
            candidate_rows=[entry.vector_row for entry in self.entries.values()],
            query_vector=query_vector,
        )
