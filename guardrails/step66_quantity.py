"""Step 6.6: subtype labels are categories, not numerical measurements.

Only replaces the digit in the explicit disease names 'type 1 diabetes' and
 'type 2 diabetes' (or 'diabetes type 1/2') *for numeric-locality screening*.
Other numbers, dosages, units, dates, superlatives, and source checks remain
unchanged. This does NOT assert any medical claim is true.
"""
from __future__ import annotations
import re

_TYPE = re.compile(r'\b(?:type\s+([12])\s+diabetes|diabetes\s+type\s+([12]))\b', re.I)


def remove_categorical_type_numbers(text: str) -> str:
    def replace(match):
        literal = match.group(0)
        return re.sub(r'(?<!\w)[12](?!\w)',
                      lambda m: 'one' if m.group() == '1' else 'two', literal)
    return _TYPE.sub(replace, text)
