from collections.abc import Sequence
from os import cpu_count

import numpy as np
from onnxruntime import InferenceSession, SessionOptions
from tokenizers import Encoding, Tokenizer

from config.config import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MAX_LENGTH,
    EMBEDDING_MODEL_DIR,
    EMBEDDING_SIZE,
)

TOKENIZER_PATH = EMBEDDING_MODEL_DIR / "tokenizer.json"
MODEL_PATH = EMBEDDING_MODEL_DIR / "model.onnx"


class MiniLM:
    def __init__(self) -> None:
        if not TOKENIZER_PATH.is_file() or not MODEL_PATH.is_file():
            raise FileNotFoundError("MiniLM files missing. Run prepare --model.")
        self.tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
        self.tokenizer.enable_truncation(max_length=EMBEDDING_MAX_LENGTH)
        self.tokenizer.no_padding()
        self.pad_id = self.tokenizer.token_to_id("[PAD]")
        options = SessionOptions()
        options.intra_op_num_threads = min(4, cpu_count() or 1)
        self.session = InferenceSession(
            str(MODEL_PATH), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_names = {item.name for item in self.session.get_inputs()}

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            raise ValueError("MiniLM requires at least one text.")
        tokens = self.tokenizer.encode_batch(list(texts))
        ordered_rows = sorted(range(len(tokens)), key=lambda row: len(tokens[row].ids))
        vectors = np.empty((len(tokens), EMBEDDING_SIZE), dtype=np.float32)
        for start in range(0, len(ordered_rows), EMBEDDING_BATCH_SIZE):
            rows = ordered_rows[start : start + EMBEDDING_BATCH_SIZE]
            batch = [tokens[row] for row in rows]
            length = len(batch[-1].ids)
            for token in batch:
                token.pad(length, pad_id=self.pad_id, pad_token="[PAD]")
            vectors[rows] = self._encode_batch(batch)
        return vectors

    def _encode_batch(self, tokens: list[Encoding]) -> np.ndarray:
        mask = np.asarray([token.attention_mask for token in tokens], dtype=np.int64)
        inputs = {
            "input_ids": np.asarray([token.ids for token in tokens], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.asarray([token.type_ids for token in tokens], dtype=np.int64),
        }
        hidden = self.session.run(["last_hidden_state"], {
            name: array for name, array in inputs.items() if name in self.input_names
        })[0]
        weights = mask[..., None].astype(np.float32)
        pooled = (hidden * weights).sum(axis=1) / weights.sum(axis=1).clip(min=1)
        return pooled / np.linalg.norm(pooled, axis=1, keepdims=True).clip(min=1e-12)
