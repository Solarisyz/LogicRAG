import json
from dataclasses import dataclass
from hashlib import sha256 as digest
from pathlib import Path

import numpy as np

from config.config import (
    CACHE_DIR,
    EMBEDDING_MAX_LENGTH,
    EMBEDDING_REVISION,
    EMBEDDING_SIZE,
)
from src.data import dataset_paths
from src.retrieval.minilm import MiniLM
from src.utils.files import atomic_file, sha256


@dataclass(frozen=True, slots=True)
class CorpusChunk:
    chunk_id: str
    title: str
    text: str

    @property
    def search_text(self) -> str:
        return f"{self.title}\n{self.text}"


def read_corpus(path: Path) -> list[CorpusChunk]:
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError(f"Expected a nonempty list of passages in {path}.")
    by_id = {}
    for row, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Invalid passage at row {row} in {path}.")
        title, content = record.get("title"), record.get("text")
        if not isinstance(title, str) or not isinstance(content, str):
            raise ValueError(f"Title or passage text is missing at row {row} in {path}.")
        title, content = title.strip(), content.strip()
        identity = json.dumps([title, content], ensure_ascii=False).encode("utf-8")
        chunk_id = digest(identity).hexdigest()
        by_id[chunk_id] = CorpusChunk(chunk_id, title, content)
    return sorted(by_id.values(), key=lambda chunk: chunk.chunk_id)


@dataclass(slots=True)
class CorpusIndex:
    chunks: list[CorpusChunk]
    vectors: np.ndarray
    path: Path
    corpus_sha256: str

    @classmethod
    def load(cls, dataset: str, encoder: MiniLM) -> "CorpusIndex":
        _, corpus_path, manifest_path = dataset_paths(dataset)
        fingerprint = sha256(corpus_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if fingerprint != manifest["files"][corpus_path.name]:
            raise ValueError(f"Corpus does not match the frozen manifest: {corpus_path}.")
        chunks = read_corpus(corpus_path)
        index_path = (
            CACHE_DIR / "indexes" / dataset
            / f"{fingerprint}-{EMBEDDING_REVISION}-{EMBEDDING_MAX_LENGTH}-mean-v1.npy"
        )
        shape = (len(chunks), EMBEDDING_SIZE)
        if not index_path.is_file():
            vectors = encoder.encode([chunk.search_text for chunk in chunks])
            if vectors.shape != shape or vectors.dtype != np.float32:
                raise ValueError("MiniLM produced an unexpected vector shape or dtype.")
            with atomic_file(index_path) as temporary, temporary.open("wb") as file:
                np.save(file, vectors, allow_pickle=False)
        vectors = np.load(index_path, mmap_mode="r", allow_pickle=False)
        if vectors.shape != shape or vectors.dtype != np.float32:
            raise ValueError(f"Unexpected vector shape or dtype in {index_path}.")
        return cls(chunks, vectors, index_path, fingerprint)
