"""Offline native embedding tests: real tensor pooling, fake model/encoder, no downloads."""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from retrieval.embedding_model import (DIMENSIONS, MAX_LENGTH, MODEL_ID, MODEL_REVISION,
                                       NativePubMedBERT, masked_mean_pool, normalize_vectors)
from retrieval.pubmedbert import PubMedBERTRetriever, build_index
from retrieval.fast_pubmedbert import FastPubMedBERTRetriever


class FakeEncoder:
    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.append(list(texts))
        vectors = np.zeros((len(texts), DIMENSIONS), dtype=np.float32)
        for i, text in enumerate(texts):
            vectors[i, 0 if "asthma" in text else 1] = 2.0
        return vectors


def corpus(tmp_path):
    chunks = tmp_path / "chunks.jsonl"
    rows = [dict(chunk_id="a", text="asthma symptoms", title="Asthma", publisher="NIH", source_url="https://nih.gov/a"),
            dict(chunk_id="p", text="pneumonia symptoms", title="Pneumonia", publisher="NIH", source_url="https://nih.gov/p")]
    chunks.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return chunks


def create_index(tmp_path):
    index = tmp_path / "pubmedbert_native"
    encoder = FakeEncoder()
    build_index(batch_size=1, chunks_path=corpus(tmp_path), index_dir=index, encoder=encoder)
    return index, encoder


def test_native_index_build_search_cache_and_legacy_preservation(tmp_path):
    legacy = tmp_path / "pubmedbert"
    legacy.mkdir()
    (legacy / "embeddings.npy").write_bytes(b"old index")
    index, encoder = create_index(tmp_path)
    assert encoder.calls == [["asthma symptoms"], ["pneumonia symptoms"]]
    assert (legacy / "embeddings.npy").read_bytes() == b"old index"
    manifest = json.loads((index / "manifest.json").read_text())
    assert manifest["embedding"]["model"] == MODEL_ID
    assert manifest["embedding"]["revision"] == MODEL_REVISION
    assert manifest["chunk_count"] == 2
    base = PubMedBERTRetriever(index_dir=index, encoder=encoder)
    fast = FastPubMedBERTRetriever(index_dir=index, encoder=encoder)
    assert base.search("asthma", 2) == fast.search("asthma", 2)
    assert fast.search_many(["asthma", "pneumonia"], 1)[1][0].chunk_id == "p"
    assert fast.cache_stats()["embedding_calls"] == 2
    assert fast.search_many(["asthma", "pneumonia"], 0) == [[], []]


def test_old_index_without_manifest_rejected(tmp_path):
    np.save(tmp_path / "embeddings.npy", np.ones((2, DIMENSIONS), dtype=np.float32))
    with pytest.raises(FileNotFoundError, match="manifest"):
        PubMedBERTRetriever(index_dir=tmp_path, encoder=FakeEncoder())


def test_mismatched_model_revision_rejected(tmp_path):
    index, encoder = create_index(tmp_path)
    path = index / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["embedding"]["revision"] = "different"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="specification"):
        PubMedBERTRetriever(index_dir=index, encoder=encoder)


@pytest.mark.parametrize("name", ["metadata.jsonl", "embeddings.npy"])
def test_changed_index_files_rejected(tmp_path, name):
    index, encoder = create_index(tmp_path)
    with (index / name).open("ab") as file:
        file.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        PubMedBERTRetriever(index_dir=index, encoder=encoder)


def test_interrupted_build_not_published(tmp_path):
    encoder = FakeEncoder()
    encoder.encode = Mock(side_effect=[np.ones((1, DIMENSIONS), dtype=np.float32), RuntimeError("fake failure")])
    index = tmp_path / "pubmedbert_native"
    with pytest.raises(RuntimeError, match="fake failure"):
        build_index(batch_size=1, chunks_path=corpus(tmp_path), index_dir=index, encoder=encoder)
    assert not index.exists()
    assert not list(tmp_path.glob(".pubmedbert_native_build_*"))


def test_existing_index_never_overwritten(tmp_path):
    index, encoder = create_index(tmp_path)
    manifest_before = (index / "manifest.json").read_bytes()
    with pytest.raises(FileExistsError):
        build_index(chunks_path=corpus(tmp_path), index_dir=index, encoder=encoder)
    assert (index / "manifest.json").read_bytes() == manifest_before


@pytest.mark.parametrize("value", [0.0, np.nan, np.inf])
def test_invalid_embeddings_fail_closed(value):
    with pytest.raises(ValueError):
        normalize_vectors(np.full((1, DIMENSIONS), value, dtype=np.float32))


def test_masked_mean_excludes_padding():
    import torch
    hidden = torch.tensor([[[1., 3.], [3., 5.], [100., 100.]], [[2., 4.], [6., 8.], [10., 12.]]])
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    assert torch.allclose(masked_mean_pool(hidden, mask), torch.tensor([[2., 4.], [6., 8.]]))


def test_native_model_is_lazy_pinned_batched_and_normalized(monkeypatch):
    import torch
    batches = []
    def tokenize(texts, **kwargs):
        batches.append((texts, kwargs))
        return {"input_ids": torch.ones((len(texts), 3), dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1, 0]] * len(texts))}
    model = Mock()
    model.to.return_value = model
    model.eval.return_value = model
    model.config.hidden_size = DIMENSIONS
    def forward(**inputs):
        assert not torch.is_grad_enabled()
        hidden = torch.zeros((len(inputs["input_ids"]), 3, DIMENSIONS))
        hidden[:, 0, 0] = 1.
        hidden[:, 1, 1] = 1.
        hidden[:, 2, 2] = 100.
        return SimpleNamespace(last_hidden_state=hidden)
    model.side_effect = forward
    auto_model = SimpleNamespace(from_pretrained=Mock(return_value=model))
    auto_tokenizer = SimpleNamespace(from_pretrained=Mock(return_value=tokenize))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoModel=auto_model, AutoTokenizer=auto_tokenizer))
    encoder = NativePubMedBERT(device="cpu", batch_size=2)
    assert not auto_model.from_pretrained.called
    matrix = encoder.encode(["one", "two", "three"])
    assert matrix.shape == (3, DIMENSIONS) and matrix.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1., atol=1e-6)
    assert np.all(matrix[:, 2] == 0.)
    assert [len(texts) for texts, _ in batches] == [2, 1]
    assert all(kwargs["max_length"] == MAX_LENGTH for _, kwargs in batches)
    encoder.encode(["four"])
    auto_model.from_pretrained.assert_called_once_with(MODEL_ID, revision=MODEL_REVISION, trust_remote_code=False, use_safetensors=True)
    auto_tokenizer.from_pretrained.assert_called_once_with(MODEL_ID, revision=MODEL_REVISION, trust_remote_code=False)


def test_duplicate_chunk_ids_rejected(tmp_path):
    source = corpus(tmp_path)
    first = source.read_text().splitlines()[0]
    source.write_text(first + "\n" + first)
    with pytest.raises(ValueError, match="Duplicate"):
        build_index(chunks_path=source, index_dir=tmp_path / "native", encoder=FakeEncoder())
