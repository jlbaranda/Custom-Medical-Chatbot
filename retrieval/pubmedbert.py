"""Native PubMedBERT cosine index. The older Ollama index is never reused."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from guardrails.types import Passage
from .embedding_model import (DIMENSIONS, MODEL_ID, NativePubMedBERT,
                              embedding_spec, normalize_vectors)

ROOT = Path(__file__).resolve().parents[1]
CHUNKS_PATH = ROOT / "data" / "chunks" / "chunks.jsonl"
INDEX_DIR = ROOT / "data" / "index" / "pubmedbert_native"
EMBEDDING_MODEL = MODEL_ID


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_chunks(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows:
        raise ValueError("Cannot build or load an empty PubMedBERT index")
    ids = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("chunk_id"), str) or not row["chunk_id"].strip():
            raise ValueError("Invalid or missing chunk_id")
        if row["chunk_id"] in ids:
            raise ValueError("Duplicate chunk_id in PubMedBERT metadata")
        ids.add(row["chunk_id"])
        if not isinstance(row.get("text"), str) or not row["text"].strip():
            raise ValueError("Empty or invalid chunk text")
    return rows


def _checked_vectors(vectors, count: int, dimensions: int = DIMENSIONS):
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.shape != (count, dimensions) or not np.isfinite(matrix).all():
        raise ValueError("Invalid PubMedBERT embedding dimensions or values")
    return normalize_vectors(matrix)


def build_index(batch_size: int = 8, *, chunks_path: Path | None = None,
                index_dir: Path | None = None, device: str | None = None,
                encoder=None) -> None:
    """Build beside the destination; publish only after all batches succeed.

    Deliberately refuses to overwrite an existing index. Move the existing native
    directory aside before a rebuild. The old Ollama directory is untouched.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    chunks_path = Path(chunks_path or CHUNKS_PATH)
    index_dir = Path(index_dir or INDEX_DIR)
    if index_dir.exists():
        raise FileExistsError(f"Index already exists: {index_dir}. Move it aside before rebuilding.")
    chunks = _read_chunks(chunks_path)
    print(f"Loaded {len(chunks)} chunks. Native model: {MODEL_ID}")
    encoder = encoder if encoder is not None else NativePubMedBERT(device=device, batch_size=batch_size)
    index_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".pubmedbert_native_build_", dir=index_dir.parent))
    matrix = None
    try:
        matrix = np.lib.format.open_memmap(staging / "embeddings.npy", mode="w+", dtype=np.float32,
                                           shape=(len(chunks), DIMENSIONS))
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            vectors = encoder.encode([row["text"] for row in batch])
            matrix[start:start + len(batch)] = _checked_vectors(vectors, len(batch))
            print(f"Embedded {start + len(batch)}/{len(chunks)}", flush=True)
        matrix.flush()
        # Close the mapping before moving the directory (Windows).
        matrix._mmap.close()
        matrix = None
        metadata = staging / "metadata.jsonl"
        with metadata.open("w", encoding="utf-8", newline="\n") as handle:
            for row in chunks:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest = {"schema": 1, "embedding": embedding_spec(), "chunk_count": len(chunks),
                    "metadata_sha256": _sha256(metadata),
                    "embeddings_sha256": _sha256(staging / "embeddings.npy")}
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if index_dir.exists():
            raise FileExistsError(f"Index appeared during build: {index_dir}")
        staging.rename(index_dir)
        print(f"Native index ready: {index_dir} ({len(chunks)}, {DIMENSIONS})")
    finally:
        if matrix is not None:
            matrix._mmap.close()
        if staging.exists():
            shutil.rmtree(staging)


class PubMedBERTRetriever:
    def __init__(self, *, index_dir: Path | None = None, encoder=None):
        self.index_dir = Path(index_dir or INDEX_DIR)
        manifest_path = self.index_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Native index manifest missing: {manifest_path}. Run python scripts/build_rag_index.py")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema") != 1 or manifest.get("embedding") != embedding_spec():
            raise ValueError("Incompatible PubMedBERT index embedding specification; rebuild the native index")
        metadata = self.index_dir / "metadata.jsonl"
        embeddings = self.index_dir / "embeddings.npy"
        if _sha256(metadata) != manifest.get("metadata_sha256") or _sha256(embeddings) != manifest.get("embeddings_sha256"):
            raise ValueError("Native index checksum mismatch; rebuild the native index")
        self.chunks = _read_chunks(metadata)
        self.embeddings = np.load(embeddings, allow_pickle=False, mmap_mode="r")
        if (self.embeddings.shape != (len(self.chunks), DIMENSIONS)
                or self.embeddings.dtype != np.float32
                or manifest.get("chunk_count") != len(self.chunks)):
            raise ValueError("Native index metadata and embedding dimensions do not match")
        for start in range(0, len(self.chunks), 4096):
            batch = self.embeddings[start:start + 4096]
            if not np.isfinite(batch).all() or not np.allclose(np.linalg.norm(batch, axis=1), 1, atol=1e-4):
                raise ValueError("Native index contains invalid or unnormalized vectors")
        self._encoder = encoder if encoder is not None else NativePubMedBERT()

    def _embed_texts(self, texts):
        return _checked_vectors(self._encoder.encode(texts), len(texts), self.embeddings.shape[1])

    def search(self, query: str, k: int) -> list[Passage]:
        if k < 1:
            return []
        vector = self._embed_texts([query])[0]
        scores = self.embeddings @ vector
        indices = np.argsort(scores)[::-1][:k]
        return [Passage(chunk_id=self.chunks[i]["chunk_id"], text=self.chunks[i]["text"],
                        title=self.chunks[i].get("title", ""), publisher=self.chunks[i].get("publisher", ""),
                        source_url=self.chunks[i].get("source_url", ""), score=float(scores[i]))
                for i in indices]
