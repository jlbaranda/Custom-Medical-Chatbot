"""MedCPT reranking with shared inference batches and bounded in-memory caching.

This uses the SAME pretrained model, same tokenizer limits and raw logits as the
existing cross-encoder. It does not replace/recalibrate the relevance gate.
Batching can produce tiny floating-point variations, so compare edge cases in
real evaluation before treating scores as numerically identical.
"""
from __future__ import annotations

from collections import OrderedDict
import os
from threading import RLock
from typing import Sequence

from .retrieval import CrossEncoderReranker
from .types import Passage


class FastCrossEncoderReranker(CrossEncoderReranker):
    def __init__(self, model_name: str, max_length: int = 512,
                 quantize: bool = False, *, batch_size: int | None = None,
                 cache_size: int | None = None, device: str | None = None):
        if batch_size is None:
            batch_size = int(os.environ.get("MEDICAL_RERANK_BATCH_SIZE", "16"))
        if cache_size is None:
            cache_size = int(os.environ.get("MEDICAL_RERANK_CACHE_SIZE", "512"))
        if device is None:
            device = os.environ.get("MEDICAL_RERANK_DEVICE", "cpu").lower().strip()
        if batch_size < 1 or cache_size < 0:
            raise ValueError("batch_size must be >= 1; cache_size must be >= 0")
        if device not in ("cpu", "cuda"):
            raise ValueError("MEDICAL_RERANK_DEVICE must be cpu or cuda")
        if device == "cuda" and quantize:
            raise ValueError("PyTorch dynamic int8 quantization is CPU-only; do not combine with CUDA")
        super().__init__(model_name, max_length=max_length, quantize=quantize)
        if device == "cuda":
            if not self._torch.cuda.is_available():
                raise RuntimeError("CUDA was requested but PyTorch CUDA is unavailable")
            self.model = self.model.to("cuda")
        self.device = device
        self.batch_size = batch_size
        self.cache_size = cache_size
        self._score_cache: OrderedDict[tuple[str, str, str, str], float] = OrderedDict()
        self._cache_lock = RLock()
        self.model_forward_calls = 0
        self.pair_cache_hits = 0

    @staticmethod
    def _key(query: str, p: Passage) -> tuple[str, str, str, str]:
        # Include the passage text so a rebuilt corpus never gets stale scores.
        return (query, p.chunk_id, p.title, p.text)

    def rerank_many(self, tasks: Sequence[tuple[str, list[Passage]]]) -> list[list[Passage]]:
        """Rerank N independent queries with shared MedCPT forward passes.

        Each query's passages are scored against THAT query. Scores are never
        mixed between topics, and each result is sorted independently.
        """
        if not tasks:
            return []
        with self._cache_lock:
            missing: OrderedDict[tuple[str, str, str, str], tuple[str, Passage]] = OrderedDict()
            existing: dict[tuple[str, str, str, str], float] = {}
            for query, passages in tasks:
                for p in passages:
                    key = self._key(query, p)
                    if key in self._score_cache:
                        self.pair_cache_hits += 1
                        existing[key] = self._score_cache[key]
                        self._score_cache.move_to_end(key)
                    elif key not in missing:
                        missing[key] = (query, p)

            scored: dict[tuple[str, str, str, str], float] = {}
            items = list(missing.items())
            for start in range(0, len(items), self.batch_size):
                batch = items[start:start + self.batch_size]
                questions = [query for _, (query, _) in batch]
                documents = [f"{p.title}. {p.text}" if p.title else p.text
                             for _, (_, p) in batch]
                with self._torch.inference_mode():
                    enc = self.tokenizer(
                        questions,
                        documents,
                        truncation=True,
                        max_length=self.max_length,
                        padding=True,
                        return_tensors="pt",
                    )
                    if self.device == "cuda":
                        enc = {key: value.to("cuda") for key, value in enc.items()}
                    raw = self.model(**enc).logits.reshape(-1).tolist()
                if len(raw) != len(batch):
                    raise RuntimeError("MedCPT returned an unexpected number of scores")
                self.model_forward_calls += 1
                for (key, _), value in zip(batch, raw):
                    value = float(value)
                    if not (float("-inf") < value < float("inf")):
                        raise ValueError("MedCPT returned a non-finite rerank score")
                    scored[key] = value
                    if self.cache_size:
                        self._score_cache[key] = value
                        self._score_cache.move_to_end(key)
                        while len(self._score_cache) > self.cache_size:
                            self._score_cache.popitem(last=False)

            results: list[list[Passage]] = []
            for query, passages in tasks:
                rescored: list[Passage] = []
                for p in passages:
                    key = self._key(query, p)
                    if key in scored:
                        score = scored[key]
                    else:
                        score = existing[key]
                    rescored.append(Passage(p.chunk_id, p.text, p.title,
                                            p.publisher, p.source_url, score))
                results.append(sorted(rescored, key=lambda p: p.score, reverse=True))
            return results

    def rerank(self, query: str, passages: list[Passage]) -> list[Passage]:
        return self.rerank_many([(query, passages)])[0]

    def cache_stats(self) -> dict[str, int]:
        with self._cache_lock:
            return {
                "model_forward_calls": self.model_forward_calls,
                "pair_cache_hits": self.pair_cache_hits,
                "pair_cache_entries": len(self._score_cache),
            }
