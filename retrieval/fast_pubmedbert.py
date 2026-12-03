"""Memory-bounded, batched native PubMedBERT query retrieval.

The native index and cosine ranking formula are shared with pubmedbert.py.
Question text and embeddings are cached *in process only*; nothing is written
persistently and no user query appears in benchmark/cache diagnostic output.
"""
from __future__ import annotations

from collections import OrderedDict
import os
from threading import RLock
from typing import Sequence

import numpy as np

from guardrails.types import Passage
from .pubmedbert import PubMedBERTRetriever


class FastPubMedBERTRetriever(PubMedBERTRetriever):
    def __init__(self, *, cache_size: int | None = None, index_dir=None, encoder=None):
        if cache_size is None:
            cache_size = int(os.environ.get("MEDICAL_QUERY_CACHE_SIZE", "64"))
        if cache_size < 0:
            raise ValueError("cache_size cannot be negative")
        super().__init__(index_dir=index_dir, encoder=encoder)
        self._cache_size = cache_size
        self._query_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_lock = RLock()
        self.embedding_calls = 0
        self.query_cache_hits = 0

    def _embed_many(self, queries: Sequence[str]) -> list[np.ndarray]:
        # Preserve request order, but embed each missing distinct query once.
        cached = {query: self._query_cache[query]
                  for query in queries if query in self._query_cache}
        missing: list[str] = []
        seen: set[str] = set()
        for query in queries:
            if query not in self._query_cache and query not in seen:
                seen.add(query)
                missing.append(query)

        computed: dict[str, np.ndarray] = {}
        if missing:
            normalized = self._embed_texts(missing)
            self.embedding_calls += 1
            for query, vector in zip(missing, normalized):
                computed[query] = vector
                if self._cache_size:
                    self._query_cache[query] = vector
                    self._query_cache.move_to_end(query)
                    while len(self._query_cache) > self._cache_size:
                        self._query_cache.popitem(last=False)

        vectors: list[np.ndarray] = []
        for query in queries:
            if query in computed:
                vectors.append(computed[query])
            else:
                self.query_cache_hits += 1
                vectors.append(cached[query])
                if query in self._query_cache:
                    self._query_cache.move_to_end(query)
        return vectors

    def search_many(self, queries: Sequence[str], k: int) -> list[list[Passage]]:
        """One native encoder call for uncached comparison questions (bounded batches)."""
        if not queries:
            return []
        if k < 1:
            return [[] for _ in queries]
        with self._cache_lock:
            vectors = self._embed_many(queries)
        results: list[list[Passage]] = []
        for vector in vectors:
            # Identical cosine scoring / argsort to PubMedBERTRetriever.search.
            scores = self.embeddings @ vector
            indices = np.argsort(scores)[::-1][:k]
            results.append([
                Passage(
                    chunk_id=self.chunks[index]["chunk_id"],
                    text=self.chunks[index]["text"],
                    title=self.chunks[index].get("title", ""),
                    publisher=self.chunks[index].get("publisher", ""),
                    source_url=self.chunks[index].get("source_url", ""),
                    score=float(scores[index]),
                )
                for index in indices
            ])
        return results

    def search(self, query: str, k: int) -> list[Passage]:
        return self.search_many([query], k)[0]

    def cache_stats(self) -> dict[str, int]:
        with self._cache_lock:
            return {
                "embedding_calls": self.embedding_calls,
                "query_cache_hits": self.query_cache_hits,
                "query_cache_entries": len(self._query_cache),
            }
