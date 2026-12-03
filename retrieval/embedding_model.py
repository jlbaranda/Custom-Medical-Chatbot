"""Native, pinned PubMedBERT sentence embeddings; no network inference service."""
from __future__ import annotations

import os
from threading import RLock
from typing import Sequence

import numpy as np

MODEL_ID = "NeuML/pubmedbert-base-embeddings"
MODEL_REVISION = "b79526d6ef3645e0df4530322e266f24c829f5ef"
DIMENSIONS = 768
MAX_LENGTH = 512


def embedding_spec() -> dict:
    return {"backend": "huggingface-transformers", "model": MODEL_ID,
            "revision": MODEL_REVISION, "dimensions": DIMENSIONS,
            "max_length": MAX_LENGTH, "pooling": "attention_mask_mean",
            "normalization": "l2", "dtype": "float32"}


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("Invalid embedding dimensions or nonfinite values")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 1e-12):
        raise ValueError("Invalid zero or nonfinite embedding norm")
    return matrix / norms


def masked_mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(dtype=last_hidden_state.dtype)
    return (last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)


class NativePubMedBERT:
    """Load the model once, lazily; all actual embedding computation is local."""
    def __init__(self, *, device: str | None = None, batch_size: int | None = None):
        self.device = (device or os.environ.get("MEDICAL_EMBED_DEVICE", "cpu")).strip().lower()
        if self.device not in ("cpu", "cuda"):
            raise ValueError("MEDICAL_EMBED_DEVICE must be cpu or cuda")
        self.batch_size = batch_size if batch_size is not None else int(os.environ.get("MEDICAL_EMBED_BATCH_SIZE", "8"))
        if self.batch_size < 1:
            raise ValueError("Embedding batch size must be positive")
        self._lock = RLock()
        self._model = None
        self._tokenizer = None
        self._torch = None

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("MEDICAL_EMBED_DEVICE=cuda requested but PyTorch CUDA is unavailable")
        # Both model and tokenizer use the same immutable revision. No remote code or pickle weights.
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, trust_remote_code=False)
        model = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION,
                                          trust_remote_code=False, use_safetensors=True)
        model = model.to(device=self.device, dtype=torch.float32).eval()
        if model.config.hidden_size != DIMENSIONS:
            raise ValueError("Unexpected native PubMedBERT embedding dimensions")
        self._torch, self._tokenizer, self._model = torch, tokenizer, model

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if isinstance(texts, str):
            raise TypeError("encode expects a sequence of strings, not one string")
        if not texts:
            return np.empty((0, DIMENSIONS), dtype=np.float32)
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Cannot embed blank or non-string text")
        with self._lock:
            self._load()
            batches = []
            with self._torch.inference_mode():
                for start in range(0, len(texts), self.batch_size):
                    inputs = self._tokenizer(list(texts[start:start + self.batch_size]),
                                             padding=True, truncation=True, max_length=MAX_LENGTH,
                                             return_tensors="pt")
                    inputs = {key: value.to(self.device) for key, value in inputs.items()}
                    output = self._model(**inputs)
                    pooled = masked_mean_pool(output.last_hidden_state, inputs["attention_mask"])
                    batches.append(pooled.float().cpu().numpy())
            matrix = np.concatenate(batches, axis=0)
            if matrix.shape != (len(texts), DIMENSIONS):
                raise ValueError("Unexpected native PubMedBERT embedding dimensions")
            return normalize_vectors(matrix)
