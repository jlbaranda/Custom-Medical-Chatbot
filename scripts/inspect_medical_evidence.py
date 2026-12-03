"""Inspect the already-indexed trusted evidence for an exact medical topic.

No Groq/Ollama calls, model loading, or data changes.

Example:
  python scripts/inspect_medical_evidence.py --topic stroke --terms CT MRI imaging diagnosis
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METADATA = ROOT / "data/index/pubmedbert_native/metadata.jsonl"


def matching_chunks(path: Path, topic: str, terms: list[str], limit: int = 10) -> list[dict]:
    if limit < 1:
        raise ValueError("limit must be a positive integer")
    if not topic.strip():
        raise ValueError("topic must not be blank")
    if not path.is_file():
        raise FileNotFoundError(f"Index metadata missing: {path}. Build the RAG index first.")
    patterns = [(term, re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)", re.I))
                for term in terms if term.strip()]
    matches = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            chunk = json.loads(line)
            title = str(chunk.get("title", ""))
            parents = " ".join(chunk.get("parent_topics") or [])
            if topic.casefold() not in (title + " " + parents).casefold():
                continue
            content = str(chunk.get("text", ""))
            found = [term for term, pattern in patterns if pattern.search(content)]
            if not found:
                continue
            first = min(m.start() for _, pattern in patterns
                        if (m := pattern.search(content)) is not None)
            start = max(0, first - 85)
            end = min(len(content), first + 240)
            excerpt = " ".join(content[start:end].split())
            if start:
                excerpt = "..." + excerpt
            if end < len(content):
                excerpt += "..."
            matches.append({
                "chunk_id": chunk.get("chunk_id", ""),
                "title": title,
                "source_url": chunk.get("source_url", ""),
                "matched_terms": found,
                "excerpt": excerpt,
            })
    matches.sort(key=lambda item: (-len(item["matched_terms"]), item["title"], item["chunk_id"]))
    return matches[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", required=True, help="Medical topic in the source title or parent topics")
    parser.add_argument("--terms", nargs="+", default=["diagnosis", "test", "imaging", "CT", "MRI"],
                        help="Search terms to locate in trusted indexed source text")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--metadata-path", type=Path, default=DEFAULT_METADATA)
    args = parser.parse_args()
    for i, item in enumerate(matching_chunks(args.metadata_path, args.topic, args.terms, args.limit), 1):
        print(f"\n[{i}] {item['title']} | {item['chunk_id']}")
        print("Terms:", ", ".join(item["matched_terms"]))
        print("URL:", item["source_url"])
        print("Excerpt:", item["excerpt"])


if __name__ == "__main__":
    main()
