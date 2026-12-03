"""Stream all English topics from MedlinePlus XML; selected topics remain optional."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from ingestion.common.language_filters import is_english_language
from ingestion.discovery.medlineplus.parse_topics import extract_topic, _find_topic_title


def all_english_topics(xml_path: Path, *, selected: list[str] | None = None,
                       limit: int = 0) -> list[dict]:
    if limit < 0:
        raise ValueError("topic limit must not be negative")
    wanted = {name.casefold().strip() for name in selected} if selected is not None else None
    records: list[dict] = []
    seen: set[str] = set()
    for _, element in ET.iterparse(xml_path, events=("end",)):
        if element.tag != "health-topic":
            continue
        try:
            if not is_english_language(element.get("language") or "English"):
                continue
            title = _find_topic_title(element)
            key = title.casefold()
            if not title or key in seen or (wanted is not None and key not in wanted):
                continue
            record = extract_topic(element)
            if not record.get("url") or not record.get("medlineplus_summary", {}).get("text"):
                continue
            records.append(record)
            seen.add(key)
            if limit and len(records) >= limit:
                break
        finally:
            element.clear()
    if wanted is not None and not limit:
        missing = wanted - seen
        if missing:
            raise ValueError("Selected topics missing from XML: " + ", ".join(sorted(missing)))
    if not records:
        raise ValueError("No English MedlinePlus topics with summaries found")
    return records
