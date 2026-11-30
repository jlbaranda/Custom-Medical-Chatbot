"""MedlinePlus topic names and aliases discovered by Step 6 XML ingestion.

The catalog only influences detection of explicitly named comparisons; it does
not confer medical truth, change source relevance scores, or authorize citations.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

CATALOG_PATH = Path(__file__).resolve().parents[1] / "data/discovery/medlineplus/topic_catalog.json"


@lru_cache(maxsize=8)
def _load_catalog(path: str, mtime_ns: int) -> dict[str, tuple[str, ...]]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, list):
        return {}
    entries: dict[str, tuple[str, ...]] = {}
    for item in data[:10000]:
        if not isinstance(item, dict):
            continue
        title = item.get("title")
        aliases = item.get("aliases", [])
        if not isinstance(title, str) or not 3 <= len(title.strip()) <= 90:
            continue
        key = title.strip().casefold()
        if not isinstance(aliases, list):
            aliases = []
        texts = [key] + [a.strip().casefold() for a in aliases
                         if isinstance(a, str) and 4 <= len(a.strip()) <= 80]
        entries[key] = tuple(dict.fromkeys(texts))
    return entries


def topics() -> dict[str, tuple[str, ...]]:
    try:
        return _load_catalog(str(CATALOG_PATH), CATALOG_PATH.stat().st_mtime_ns)
    except OSError:
        return {}


def topic_aliases(topic: str, defaults: dict[str, tuple[str, ...]]) -> tuple[str, ...]:
    return defaults.get(topic, topics().get(topic, (topic,)))


def find_named_topics(question: str, defaults: dict[str, tuple[str, ...]]) -> tuple[str, str] | None:
    """Pick the two longest non-overlapping named conditions, or fail closed."""
    all_topics = {**topics(), **defaults}
    # Avoid aliases like 'flu' matching the substring of 'flute'.
    matches: list[tuple[int, int, str]] = []
    for topic, aliases in all_topics.items():
        for alias in aliases:
            for match in re.finditer(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", question, re.I):
                matches.append((match.start(), match.end(), topic))
    # Longest matches first: 'asthma in children' should not also count as 'asthma'.
    matches.sort(key=lambda m: (-(m[1] - m[0]), m[0], m[2]))
    accepted: list[tuple[int, int, str]] = []
    for match in matches:
        if any(match[0] < end and match[1] > start for start, end, _ in accepted):
            continue
        accepted.append(match)
    ordered = list(dict.fromkeys(m[2] for m in sorted(accepted)))
    return (ordered[0], ordered[1]) if len(ordered) == 2 else None
