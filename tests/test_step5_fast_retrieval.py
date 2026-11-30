"""Step 5 tests: preserve candidate ranking, thresholds, topic attribution and caching.

All tests use local fakes; no Ollama/Groq/HF network or medical data is sent.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from guardrails.fast_reranker import FastCrossEncoderReranker
from guardrails.retrieval import reranked_passages_gate, retrieval_gate
from guardrails.types import Passage

CFG = {"retrieval": {"top_k": 4, "candidates": 8, "min_rerank_score": 9.5,
                     "min_rerank_score_redirect": 8.0, "rerank_keep_margin": 2.0}}


def passage(topic, i=1, score=0):
    return Passage(f"{topic}-{i}", f"{topic.title()} causes certain symptoms {i}.",
                   f"{topic.title()} overview", "NHLBI", f"https://example.org/{topic}/{i}", score)


class FakeTorch:
    @staticmethod
    def inference_mode():
        return nullcontext()


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def reshape(self, shape):
        assert shape == -1
        return self

    def tolist(self):
        return self.values


class FakeMedCPT:
    def __init__(self):
        self.forward_calls = 0
        self.batch_sizes = []

    def __call__(self, *, queries, docs):
        import re
        self.forward_calls += 1
        self.batch_sizes.append(len(queries))
        # Vary scores by the CORRECT query and each document; avoids a fake
        # that returns plausible results even if topics were cross-mixed.
        return SimpleNamespace(logits=FakeTensor([
            (15.0 if q.lower().split()[-1].strip("?") in d.lower() else 6.0)
            - 0.1 * int(re.search(r"symptoms (\d+)", d).group(1))
            for q, d in zip(queries, docs)
        ]))


class FakeTokenizer:
    def __call__(self, queries, docs, **kwargs):
        assert kwargs["max_length"] == 512
        assert kwargs["return_tensors"] == "pt"
        return {"queries": queries, "docs": docs}


def fake_fast_reranker(*, batch_size=16, cache_size=512):
    r = object.__new__(FastCrossEncoderReranker)
    r._torch = FakeTorch()
    r.name = "fake MedCPT"
    r.model = FakeMedCPT()
    r.tokenizer = FakeTokenizer()
    r.max_length = 512
    r.device = "cpu"
    r.batch_size = batch_size
    r.cache_size = cache_size
    r._score_cache = OrderedDict()
    from threading import RLock
    r._cache_lock = RLock()
    r.model_forward_calls = 0
    r.pair_cache_hits = 0
    return r


def fake_fast_retriever(monkeypatch, *, cache_size=64):
    import retrieval.fast_pubmedbert as mod
    from retrieval.fast_pubmedbert import FastPubMedBERTRetriever

    obj = object.__new__(FastPubMedBERTRetriever)
    obj.embeddings = np.asarray([[1, 0], [0, 1], [0.8, 0.6]], np.float32)
    obj.chunks = [dict(chunk_id=f"id-{i}", text=f"text {i}", title=f"Document {i}",
                       publisher="NIH", source_url=f"url-{i}") for i in range(3)]
    obj._cache_size = cache_size
    obj._query_cache = OrderedDict()
    from threading import RLock
    obj._cache_lock = RLock()
    obj.embedding_calls = 0
    obj.query_cache_hits = 0
    calls = []

    def embed(*, model, input):
        assert model == mod.EMBEDDING_MODEL
        calls.append(input)
        qs = input if isinstance(input, list) else [input]
        return {"embeddings": [[1, 0] if "asthma" in q else [0, 1] for q in qs]}

    monkeypatch.setattr(mod.ollama, "embed", embed)
    return obj, calls


def test_batch_embeds_comparison_queries_in_one_call(monkeypatch):
    r, calls = fake_fast_retriever(monkeypatch)
    results = r.search_many(["What is asthma?", "What is pneumonia?"], 2)
    assert len(calls) == 1
    assert calls[0] == ["What is asthma?", "What is pneumonia?"]
    assert results[0][0].chunk_id == "id-0"
    assert results[1][0].chunk_id == "id-1"
    assert r.embedding_calls == 1


def test_single_retrieval_matches_cosine_scoring_and_ranking(monkeypatch):
    r, calls = fake_fast_retriever(monkeypatch)
    result = r.search("What is asthma?", 3)
    expected_scores = r.embeddings @ np.asarray([1, 0], dtype=np.float32)
    expected_order = list(np.argsort(expected_scores)[::-1][:3])
    assert [p.chunk_id for p in result] == [f"id-{i}" for i in expected_order]
    assert [p.score for p in result] == [float(expected_scores[i]) for i in expected_order]
    assert isinstance(calls[0], str)  # single-query API format preserved


def test_query_cache_returns_same_passages_without_reembedding(monkeypatch):
    r, calls = fake_fast_retriever(monkeypatch)
    before = r.search("What is asthma?", 2)
    after = r.search("What is asthma?", 2)
    assert after == before
    assert len(calls) == 1
    assert r.cache_stats()["query_cache_hits"] == 1


def test_cache_eviction_is_bounded_and_correct(monkeypatch):
    r, calls = fake_fast_retriever(monkeypatch, cache_size=1)
    r.search_many(["What is asthma?", "What is pneumonia?"], 2)
    assert r.cache_stats()["query_cache_entries"] == 1
    r.search("What is asthma?", 2)
    assert len(calls) == 2


def test_cached_vector_not_lost_if_batch_eviction_occurs(monkeypatch):
    r, calls = fake_fast_retriever(monkeypatch, cache_size=1)
    initial = r.search("What is asthma?", 2)
    batched = r.search_many(["What is asthma?", "What is pneumonia?"], 2)
    assert batched[0] == initial
    assert batched[1][0].chunk_id == "id-1"
    assert len(calls) == 2


def test_no_cache_still_deduplicates_simultaneous_embeddings(monkeypatch):
    r, calls = fake_fast_retriever(monkeypatch, cache_size=0)
    results = r.search_many(["What is asthma?", "What is asthma?"], 2)
    assert results[0] == results[1]
    assert len(calls) == 1
    assert r.cache_stats()["query_cache_entries"] == 0


def test_mismatched_embedding_dimensions_fail_closed(monkeypatch):
    r, _ = fake_fast_retriever(monkeypatch)
    import retrieval.fast_pubmedbert as mod
    monkeypatch.setattr(mod.ollama, "embed", lambda **_: {"embeddings": [[1, 2, 3]]})
    with pytest.raises(ValueError, match="dimensions"):
        r.search("What is asthma?", 2)


def test_nonfinite_embedding_fails_closed(monkeypatch):
    r, _ = fake_fast_retriever(monkeypatch)
    import retrieval.fast_pubmedbert as mod
    monkeypatch.setattr(mod.ollama, "embed", lambda **_: {"embeddings": [[float('nan'), 1]]})
    with pytest.raises(ValueError, match="dimensions"):
        r.search("What is asthma?", 2)


def test_medcpt_two_topics_share_single_forward_pass():
    r = fake_fast_reranker()
    tasks = [("What is asthma?", [passage("asthma", i) for i in range(1, 9)]),
             ("What is pneumonia?", [passage("pneumonia", i) for i in range(1, 9)])]
    ranked = r.rerank_many(tasks)
    assert r.model.forward_calls == 1
    assert r.model.batch_sizes == [16]
    assert len(ranked) == 2
    assert all(x.score >= 14 for x in ranked[0] + ranked[1])
    assert ranked[0][0].title.startswith("Asthma")
    assert ranked[1][0].title.startswith("Pneumonia")


def test_batch_size_bounds_model_forward_memory():
    r = fake_fast_reranker(batch_size=4)
    r.rerank_many([("What is asthma?", [passage("asthma", i) for i in range(1, 9)])])
    assert r.model.batch_sizes == [4, 4]


def test_exact_pair_cache_skips_model_work_on_repeat():
    r = fake_fast_reranker()
    docs = [passage("asthma", 1), passage("asthma", 2)]
    first = r.rerank("What is asthma?", docs)
    second = r.rerank("What is asthma?", docs)
    assert first == second
    assert r.model.forward_calls == 1
    assert r.pair_cache_hits == 2


def test_changed_document_text_forces_rescoring():
    r = fake_fast_reranker()
    doc = passage("asthma", 1)
    r.rerank("What is asthma?", [doc])
    altered = Passage(doc.chunk_id, doc.text + " More text.", doc.title,
                      doc.publisher, doc.source_url, doc.score)
    r.rerank("What is asthma?", [altered])
    assert r.model.forward_calls == 2


def test_cached_score_not_lost_if_batch_eviction_occurs():
    r = fake_fast_reranker(cache_size=1)
    asthma, pneumonia = passage("asthma", 1), passage("pneumonia", 1)
    initial = r.rerank("What is asthma?", [asthma])[0]
    batched = r.rerank("What is asthma?", [asthma, pneumonia])
    assert batched[0] == initial
    assert len(batched) == 2


def test_cross_encoder_cache_lru_eviction():
    r = fake_fast_reranker(cache_size=1)
    r.rerank("What is asthma?", [passage("asthma", 1)])
    r.rerank("What is asthma?", [passage("asthma", 2)])
    r.rerank("What is asthma?", [passage("asthma", 1)])
    assert r.model.forward_calls == 3
    assert r.cache_stats()["pair_cache_entries"] == 1


def test_single_passage_is_not_scalar_bug():
    r = fake_fast_reranker()
    assert len(r.rerank("What is asthma?", [passage("asthma", 1)])) == 1
    assert r.rerank("What is asthma?", []) == []


def test_repeated_query_different_topic_keeps_independent_scores():
    r = fake_fast_reranker()
    asthma = passage("asthma", 1)
    pneumonia = passage("pneumonia", 1)
    ranked = r.rerank_many([
        ("What is asthma?", [asthma, pneumonia]),
        ("What is pneumonia?", [asthma, pneumonia]),
    ])
    assert ranked[0][0].chunk_id == asthma.chunk_id
    assert ranked[1][0].chunk_id == pneumonia.chunk_id


def test_shared_rerank_gate_keeps_same_threshold_and_margin():
    docs = [passage("asthma", 1, 15), passage("asthma", 2, 8.9), passage("asthma", 3, 7.4)]
    good = reranked_passages_gate(docs, CFG)
    assert good.passed and good.top_score == 15
    assert [p.chunk_id for p in good.passages] == ["asthma-1", "asthma-2"]
    bad = reranked_passages_gate([passage("asthma", 1, 9.4)], CFG)
    assert not bad.passed and bad.passages
    redirect = reranked_passages_gate([passage("asthma", 1, 9.4)], CFG, redirect=True)
    assert redirect.passed


def test_no_evidence_is_still_blocked_even_with_fast_components():
    class FastFakeRetriever:
        def search_many(self, queries, k):
            return [[passage("asthma", 1)], []]
        def search(self, query, k):
            raise AssertionError("Should use batched path")

    class FastFakeReranker:
        def rerank_many(self, tasks):
            return [[passage("asthma", 1, 15)], []]
        def rerank(self, query, candidates):
            raise AssertionError("Should use batched path")

    gate = retrieval_gate(FastFakeRetriever(), "Compare asthma and pneumonia", CFG,
                          reranker=FastFakeReranker())
    assert not gate.passed and gate.passages == []
    assert "pneumonia" in gate.reason


def test_batched_comparison_same_source_count_and_query_order():
    class FastFakeRetriever:
        def __init__(self):
            self.queries = []
        def search_many(self, queries, k):
            self.queries = list(queries)
            assert k == CFG["retrieval"]["candidates"]
            return [[passage("asthma", 1), passage("asthma", 2)],
                    [passage("pneumonia", 1), passage("pneumonia", 2)]]
        def search(self, query, k):
            raise AssertionError("Expected search_many")

    class FastFakeReranker:
        def rerank_many(self, tasks):
            assert [q for q, _ in tasks] == ["What is asthma?", "What is pneumonia?"]
            return [[Passage(p.chunk_id, p.text, p.title, p.publisher, p.source_url, 15-i)
                     for i, p in enumerate(c)] for _, c in tasks]

    retriever = FastFakeRetriever()
    result = retrieval_gate(retriever, "What are the differences between asthma and pneumonia?",
                            CFG, reranker=FastFakeReranker())
    assert result.passed
    assert retriever.queries == ["What is asthma?", "What is pneumonia?"]
    assert result.to_dict()["topic_source_count"] == {"asthma": 2, "pneumonia": 2}
    assert len(result.passages) == 4 and result.top_score == 15


def test_batched_reranker_length_mismatch_fails_closed():
    class R:
        def search_many(self, queries, k):
            return [[passage("asthma", 1)], [passage("pneumonia", 1)]]
    class E:
        def rerank_many(self, tasks):
            return []
    with pytest.raises(RuntimeError, match="mismatched"):
        retrieval_gate(R(), "Compare asthma and pneumonia", CFG, reranker=E())


def test_cuda_quantization_is_rejected_before_model_load():
    with pytest.raises(ValueError, match="CPU-only"):
        FastCrossEncoderReranker("fake", quantize=True, device="cuda")


def test_invalid_device_is_rejected_before_model_load():
    with pytest.raises(ValueError, match="MEDICAL_RERANK_DEVICE"):
        FastCrossEncoderReranker("fake", device="tpu")
