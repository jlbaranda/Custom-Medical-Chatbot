"""Step 6: full English MedlinePlus XML -> trusted documents -> RAG chunks.

Run via `python scripts/run_ingestion.py`. Never follows arbitrary links: only
MedlinePlus-listed resources on existing allowlisted government domains, opt-in.
"""
from __future__ import annotations

import argparse
import json
import os
import hashlib
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from ingestion.chunking.chunker import chunk_text
from ingestion.discovery.medlineplus.all_topics import all_english_topics
from ingestion.discovery.medlineplus.feed import resolve_xml
from ingestion.discovery.medlineplus.parse_topics import load_selected_topics, write_outputs
from ingestion.pipeline.ingest import (
    aggregate_source_candidates, build_corpus_manifest, clean_generated_outputs,
    load_documents, write_jsonl,
)
from ingestion.sources.medlineplus.summary_documents import write_summary_document
from ingestion.sources.web.html_downloader import download_source_candidates

ROOT = Path(__file__).resolve().parents[2]


def _topic_catalog(topics: list[dict], directory: Path) -> None:
    """Supply aliases for comparisons without hardcoding ten disease names."""
    catalog = []
    for topic in topics:
        title = topic["title"]
        aliases = sorted({str(a).strip() for a in topic.get("also_called", [])
                          if isinstance(a, str) and 3 <= len(a.strip()) <= 80})
        catalog.append({"title": title, "aliases": aliases, "url": topic["url"]})
    (directory / "topic_catalog.json").write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_chunks_atomically(documents: list[dict], chunks_path: Path,
                             chunk_size_words: int, overlap_words: int) -> tuple[int, list[dict]]:
    """Only replace the existing chunk corpus after successful processing."""
    if chunk_size_words < 50 or overlap_words < 0 or overlap_words >= chunk_size_words:
        raise ValueError("Use chunk_size_words >= 50 and 0 <= overlap_words < chunk_size_words")
    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    temp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=chunks_path.parent,
                                         prefix=".step6_", suffix=".jsonl.tmp", delete=False) as output:
            temp = Path(output.name)
            for document in documents:
                for chunk in chunk_text(document["text"], document_id=document["document_id"],
                                        chunk_size_words=chunk_size_words, overlap_words=overlap_words):
                    record = chunk.to_dict()
                    record.update({
                        "document_type": document.get("document_type", ""),
                        "source_format": document.get("source_format", ""),
                        "page_count": document.get("page_count"),
                        "title": document.get("title", ""),
                        "parent_topics": document.get("parent_topics", []),
                        "publisher": document.get("publisher", ""),
                        "publisher_parent": document.get("publisher_parent", ""),
                        "source_url": document.get("source_url", ""),
                        "source_domain": document.get("source_domain", ""),
                        "source_group": document.get("source_group", ""),
                        "language": document.get("language", "en"),
                        "categories": document.get("categories", []),
                        "discovered_via": document.get("discovered_via", {}),
                        "trust_tier": document.get("trust_tier", "tier_1"),
                        "trusted_domain": document.get("trusted_domain", ""),
                    })
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    records.append(record)
        if temp is None:
            raise RuntimeError("Chunk file was not created")
        os.replace(temp, chunks_path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return len(records), records


def candidates_for_focus_only(candidates: list[dict],
                              focus_topics: tuple[str, ...]) -> list[dict]:
    """Select ONLY MedlinePlus-listed links attached to the requested topics.

    The normal trust-domain/language filters and max-page limit still apply.
    This only filters already-approved candidates; it never discovers new URLs.
    """
    targets = {title.strip().casefold() for title in focus_topics if title.strip()}
    if not targets:
        return []
    return [candidate for candidate in candidates
            if any(str(parent).casefold() in targets
                   for parent in candidate.get("parent_topics", []))]


def choose_linked_candidates(candidates: list[dict], limit: int,
                             focus_topics: tuple[str, ...] = ()) -> list[dict]:
    """Prefer educational links, spread a bounded download across medical topics.

    Raw XML ordering is often alphabetical, so simply taking the first N links
    would favor the first few alphabetical health topics. This selection never
    fetches anything itself and never expands the trust allowlist.
    """
    if limit <= 0:
        return []
    focus = {t.casefold() for t in focus_topics}
    preferred = ("start here", "symptoms", "diagnosis and tests", "prevention and risk factors",
                 "treatments and therapies", "disease management", "living with", "learn more")
    low_value = ("organizations", "find an expert", "clinical trials", "news",
                 "videos and tutorials", "pictures and photographs")

    def priority(candidate: dict) -> tuple[int, str]:
        cats = [str(c).casefold() for c in candidate.get("categories", [])]
        rank = 0 if any(any(p in c for p in preferred) for c in cats) else (2 if cats and all(any(x in c for x in low_value) for c in cats) else 1)
        return rank, str(candidate.get("url", ""))

    groups: dict[str, list[dict]] = {}
    for candidate in candidates:
        parents = candidate.get("parent_topics") or ["unknown"]
        parents = [str(p) for p in parents if p]
        parent = next((p for p in parents if p.casefold() in focus), parents[0] if parents else "unknown")
        groups.setdefault(parent, []).append(candidate)
    for group in groups.values():
        group.sort(key=priority)
    order = sorted(groups, key=lambda name: (0 if name.casefold() in focus else 1,
                        hashlib.sha256(name.casefold().encode("utf-8")).hexdigest()))
    chosen: list[dict] = []
    depth = 0
    while len(chosen) < limit:
        any_added = False
        for topic in order:
            if depth < len(groups[topic]):
                chosen.append(groups[topic][depth])
                any_added = True
                if len(chosen) == limit:
                    break
        if not any_added:
            break
        depth += 1
    return chosen


def run_step6(*, xml_url: str | None = None, xml_path: Path | None = None,
              raw_dir: Path = ROOT / "data/raw", selected_topics_path: Path | None = None,
              discovery_dir: Path = ROOT / "data/discovery/medlineplus",
              documents_root: Path = ROOT / "data/documents",
              chunks_path: Path = ROOT / "data/chunks/chunks.jsonl",
              logs_dir: Path = ROOT / "data/logs", topic_mode: str = "all",
              limit_topics: int = 0, download_linked: bool = False,
              max_linked_pages: int = 100, focus_topics: tuple[str, ...] = (),
              focus_only: bool = False,
              refresh_xml: bool = False,
              clean_generated: bool = False, chunk_size_words: int = 350,
              overlap_words: int = 60) -> dict:
    if focus_only and (not download_linked or not focus_topics):
        raise ValueError("--focus-only requires --download-linked and --focus-topics")
    if topic_mode not in {"all", "selected"}:
        raise ValueError("topic_mode must be 'all' or 'selected'")
    if limit_topics < 0 or max_linked_pages < 0:
        raise ValueError("limits must be nonnegative")
    if download_linked and max_linked_pages == 0:
        raise ValueError("Opt-in linked downloads require max_linked_pages > 0")
    if topic_mode == "selected" and selected_topics_path is None:
        raise ValueError("selected topic mode requires a selected-topics file")

    print("[1/6] Resolving official MedlinePlus XML feed...")
    source_xml, source_url = resolve_xml(xml_url=xml_url, xml_path=xml_path, raw_dir=raw_dir,
                                         refresh=refresh_xml)
    selected = load_selected_topics(selected_topics_path) if topic_mode == "selected" else None
    print("[2/6] Parsing English topic summaries and trusted outbound links...")
    topics = all_english_topics(source_xml, selected=selected, limit=limit_topics)
    print(f"  Found {len(topics)} English topics with summaries")
    if focus_only:
        available = {str(topic["title"]).casefold() for topic in topics}
        unknown = [topic for topic in focus_topics if topic.casefold() not in available]
        if unknown:
            raise ValueError("Unknown --focus-topics in MedlinePlus XML: " + ", ".join(unknown))

    # Do not delete any existing data before source XML has been verified/parsed.
    if clean_generated:
        print("  Removing generated documents/chunks/logs (--clean-generated requested)...")
        clean_generated_outputs(documents_root, chunks_path, logs_dir)

    print("[3/6] Writing MedlinePlus summary documents...")
    write_outputs(topics, discovery_dir)
    _topic_catalog(topics, discovery_dir)
    summary_count = sum(write_summary_document(topic, documents_root / "medlineplus") is not None
                        for topic in topics)

    print("[4/6] Preparing optional trusted NIH/CDC/MedlinePlus linked articles...")
    candidates = aggregate_source_candidates(topics)
    attempted = []
    if download_linked:
        # Deterministic bound; do not launch thousands of external requests.
        eligible = candidates_for_focus_only(candidates, focus_topics) if focus_only else candidates
        chosen = choose_linked_candidates(eligible, max_linked_pages, focus_topics)
        print(f"  Downloading at most {len(chosen)} of {len(eligible)} eligible trusted linked pages")
        attempted = download_source_candidates(chosen, documents_root)
    else:
        print(f"  {len(candidates)} trusted linked resources discovered; downloads skipped by default")

    print("[5/6] Rebuilding citation-ready chunk corpus...")
    documents = load_documents(documents_root)
    n_chunks, chunks = _write_chunks_atomically(documents, chunks_path,
                                                chunk_size_words, overlap_words)
    print("[6/6] Recording source provenance and corpus manifest...")
    logs_dir.mkdir(parents=True, exist_ok=True)
    if attempted:
        write_jsonl(logs_dir / "source_downloads_step6.jsonl", [r.to_dict() for r in attempted])
    manifest = build_corpus_manifest(documents, chunks)
    manifest.update({
        "pipeline": "step6_medlineplus_xml",
        "source_feed": source_url,
        "source_xml": str(source_xml),
        "topic_mode": topic_mode,
        "selected_english_topics": len(topics),
        "topic_summaries_written": summary_count,
        "trusted_link_candidates": len(candidates),
        "linked_pages_attempted": len(attempted),
        "linked_pages_downloaded": sum(r.status == "downloaded" for r in attempted),
        "limited_corpus": bool(limit_topics),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    (logs_dir / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Complete: {len(topics)} topics, {len(documents)} documents, {n_chunks} chunks")
    print("IMPORTANT: Rebuild the PubMedBERT vector index before asking chatbot questions:")
    print("  python scripts/build_rag_index.py")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest all English MedlinePlus topics from official XML")
    ap.add_argument("--xml-url", help="Official MedlinePlus dated health-topic XML URL")
    ap.add_argument("--xml-path", type=Path, help="Existing XML file or explicit download destination")
    ap.add_argument("--refresh-xml", action="store_true", help="Download the XML again")
    ap.add_argument("--mode", choices=("all", "selected"), default="all",
                    help="Ingest every English topic (default) or only the original selected topics")
    ap.add_argument("--selected-topics", type=Path,
                    default=ROOT / "ingestion/discovery/medlineplus/selected_topics.txt")
    ap.add_argument("--limit-topics", type=int, default=0, help="Small sample for testing; 0 = all")
    ap.add_argument("--download-linked", action="store_true",
                    help="Also download trusted linked NIH/CDC/MedlinePlus pages (opt-in)")
    ap.add_argument("--max-linked-pages", type=int, default=100)
    ap.add_argument("--focus-topics", default="", help="Prioritize trusted linked pages for comma-separated topic names")
    ap.add_argument("--focus-only", action="store_true",
                    help="Download linked articles ONLY for --focus-topics (keeps all topic summaries)")
    ap.add_argument("--skip-downloads", action="store_true", help="Legacy alias for default summary-only behavior")
    ap.add_argument("--clean-generated", action="store_true",
                    help="Erase generated documents, chunks and logs before rebuilding (not needed normally)")
    ap.add_argument("--discovery-dir", type=Path, default=ROOT / "data/discovery/medlineplus")
    ap.add_argument("--documents-root", type=Path, default=ROOT / "data/documents")
    ap.add_argument("--chunks-path", type=Path, default=ROOT / "data/chunks/chunks.jsonl")
    ap.add_argument("--logs-dir", type=Path, default=ROOT / "data/logs")
    ap.add_argument("--chunk-size-words", type=int, default=350)
    ap.add_argument("--overlap-words", type=int, default=60)
    args = ap.parse_args()
    if args.skip_downloads and args.download_linked:
        ap.error("--skip-downloads and --download-linked cannot both be specified")
    run_step6(xml_url=args.xml_url, xml_path=args.xml_path,
              selected_topics_path=args.selected_topics, discovery_dir=args.discovery_dir,
              documents_root=args.documents_root, chunks_path=args.chunks_path,
              logs_dir=args.logs_dir, topic_mode=args.mode, limit_topics=args.limit_topics,
              download_linked=args.download_linked, max_linked_pages=args.max_linked_pages,
              focus_topics=tuple(s.strip() for s in args.focus_topics.split(",") if s.strip()),
              focus_only=args.focus_only,
              refresh_xml=args.refresh_xml, clean_generated=args.clean_generated,
              chunk_size_words=args.chunk_size_words, overlap_words=args.overlap_words)


if __name__ == "__main__":
    main()
