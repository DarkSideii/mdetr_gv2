# Copyright 2026 Nicholas W. Harvey
# SPDX-License-Identifier: Apache-2.0

"""Read caption alternatives and map object phrases to character spans. Preserve deterministic
parsing across supported CSV layouts.
"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Iterable

IMAGE_COLUMNS = ("image", "image_name", "image_filename", "filename", "file_name", "image_path", "chip")
CAPTION_COLUMN_RE = re.compile(r"(?:captions?|sentences?|text)(?:[_\s-]*\d+)?$", re.IGNORECASE)


def _clean_caption(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip())


# Numbering is a container format, not part of the caption sent to the model.
# Match a delimiter followed by whitespace/end, so decimals such as 1.5 and
# aircraft identifiers such as B737-800 are not mistaken for list markers.
_NUMBERED_CAPTION_RE = re.compile(r"(?<!\S)(\d+)([.)])(?=\s|$)")


def _split_caption_text(value: str) -> list[str]:
    raw = value.strip()
    if not raw:
        return []
    if "||" in raw:
        parts = raw.split("||")
        if any(not part.strip() for part in parts):
            raise ValueError("Empty alternative in a ||-separated caption list.")
        return [caption for part in parts for caption in _split_caption_text(part)]

    markers = list(_NUMBERED_CAPTION_RE.finditer(raw))
    if not markers or markers[0].start() != 0:
        # Do not split normal prose merely because it contains a number.
        # A prefixed numbered list, however, must not reach CLIP as one caption.
        if len(markers) > 1 and markers[0].group(1) == "1":
            raise ValueError("Remove the preamble before the numbered caption list.")
        return [_clean_caption(raw)]

    # Prefer line-start markers when the list is multiline. For inline lists,
    # follow the initial delimiter: a sentence ending in "dock 2." must not
    # split a list written with "1) ... 2) ...".
    line_markers = [marker for marker in markers
                    if not raw[:marker.start()].rsplit("\n", 1)[-1].strip()]
    markers = (line_markers if len(line_markers) > 1 else
               [marker for marker in markers if marker.group(2) == markers[0].group(2)])

    numbers = [int(marker.group(1)) for marker in markers]
    if len(markers) > 1 and (
        numbers != list(range(1, len(markers) + 1))
        or len({marker.group(2) for marker in markers}) != 1
    ):
        raise ValueError(
            "Numbered captions must use consecutive markers starting at 1 "
            "with the same delimiter (1) ... 2) ... 3) ...)."
        )
    result = []
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(raw)
        caption = _clean_caption(raw[marker.end():end])
        if not caption:
            raise ValueError(f"Empty caption at numbered item {numbers[index]}.")
        result.append(caption)
    return result


def _parse_caption_cell(value: str) -> list[str]:
    """Read a cell once; never retain a serialized list as an extra caption."""
    raw = value.strip()
    if not raw:
        return []
    if raw.startswith(('[', '"')):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            # A quoted sentence is ordinary text unless it is valid JSON.
            if not raw.startswith("["):
                return _split_caption_text(raw)
            raise ValueError("Malformed JSON caption list.") from exc
        if isinstance(parsed, str):
            return _split_caption_text(parsed)
        if not isinstance(parsed, list) or any(
            not isinstance(item, str) or not item.strip() for item in parsed
        ):
            raise ValueError("A JSON caption list must contain nonempty strings.")
        return [caption for item in parsed for caption in _split_caption_text(item)]
    return _split_caption_text(raw)


def load_caption_table(path: str | Path) -> dict[str, list[str]]:
    """Load numbered/JSON/|| lists, caption columns, or one caption per row."""
    csv_path = Path(path).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"Caption CSV does not exist: {csv_path}")

    grouped: dict[str, list[str]] = defaultdict(list)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        lowered = {name.strip().casefold(): name for name in fieldnames}

        image_column = next((lowered[c] for c in IMAGE_COLUMNS if c in lowered), None)
        if image_column is None:
            raise ValueError(
                f"Could not find an image column in {csv_path}; found columns: {fieldnames}"
            )

        caption_columns = [
            name
            for name in fieldnames
            if CAPTION_COLUMN_RE.fullmatch(name.strip())
            and name.strip().casefold() not in IMAGE_COLUMNS
        ]

        if not caption_columns:
            raise ValueError(
                "Could not find caption columns. Expected caption, caption_1..5, "
                "sentence_1..5, text, or a numbered/JSON 'captions' column."
            )

        for row_number, row in enumerate(reader, start=2):
            raw_image = (row.get(image_column) or "").strip()
            if not raw_image:
                continue
            image_path = Path(raw_image)
            keys = {raw_image.casefold(), image_path.name.casefold(), image_path.stem.casefold()}

            captions: list[str] = []
            for column in caption_columns:
                try:
                    captions.extend(_parse_caption_cell(row.get(column) or ""))
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid captions in {csv_path}, row {row_number}, "
                        f"image {raw_image!r}, column {column!r}: {exc}"
                    ) from exc

            deduped = list(dict.fromkeys(captions))
            for key in keys:
                grouped[key].extend(c for c in deduped if c not in grouped[key])

    return dict(grouped)


def captions_for_image(table: dict[str, list[str]], image_path: Path) -> list[str]:
    for key in (
        image_path.name.casefold(),
        image_path.stem.casefold(),
        image_path.as_posix().casefold(),
    ):
        captions = table.get(key)
        if captions:
            return captions
    return []


def _pluralize_last_word(words: list[str]) -> list[str]:
    last = words[-1]
    variants = {last}
    if last == "bus":
        variants.add("buses")
    elif last.endswith(("s", "x", "z", "ch", "sh")):
        variants.add(last + "es")
    elif last.endswith("y") and len(last) > 1 and last[-2] not in "aeiou":
        variants.add(last[:-1] + "ies")
    else:
        variants.add(last + "s")
    return sorted(variants, key=len, reverse=True)


@lru_cache(maxsize=512)
def phrase_pattern(canonical_phrase: str) -> re.Pattern[str]:
    words = canonical_phrase.split()
    if not words:
        raise ValueError("Empty phrase.")
    prefix = [re.escape(word) for word in words[:-1]]
    final = "(?:" + "|".join(re.escape(v) for v in _pluralize_last_word(words)) + ")"
    pieces = prefix + [final]
    separator = r"[\s_-]+"
    return re.compile(r"(?<!\w)" + separator.join(pieces) + r"(?!\w)", re.IGNORECASE)


def find_phrase_spans(caption: str, canonical_phrase: str) -> list[tuple[int, int]]:
    return [match.span() for match in phrase_pattern(canonical_phrase).finditer(caption)]


def find_phrase_span(caption: str, canonical_phrase: str) -> tuple[int, int] | None:
    spans = find_phrase_spans(caption, canonical_phrase)
    return spans[0] if spans else None


def find_object_phrase_spans(
    caption: str,
    object_labels: Iterable[str],
    *,
    strict: bool = True,
) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    cache: dict[str, tuple[int, int] | None] = {}
    for label in object_labels:
        if label not in cache:
            cache[label] = find_phrase_span(caption, label)
        span = cache[label]
        if span is None:
            if strict:
                raise ValueError(f"Caption does not contain required class phrase '{label}': {caption}")
            span = (-1, -1)
        spans.append(span)
    return spans
