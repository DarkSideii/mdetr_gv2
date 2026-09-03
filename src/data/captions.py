from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable

IMAGE_COLUMNS = ("image", "image_name", "image_filename", "filename", "file_name", "image_path", "chip")
CAPTION_COLUMN_RE = re.compile(r"(?:captions?|sentences?|text)(?:[_\s-]*\d+)?$", re.IGNORECASE)


def _clean_caption(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip())


def load_caption_table(path: str | Path) -> dict[str, list[str]]:
    """Load either five-caption columns or one-caption-per-row CSV layouts."""
    csv_path = Path(path).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"Caption CSV does not exist: {csv_path}")

    grouped: dict[str, list[str]] = defaultdict(list)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        lowered = {name.casefold(): name for name in fieldnames}

        image_column = next((lowered[c] for c in IMAGE_COLUMNS if c in lowered), None)
        if image_column is None:
            raise ValueError(
                f"Could not find an image column in {csv_path}; found columns: {fieldnames}"
            )

        caption_columns = [
            name
            for name in fieldnames
            if CAPTION_COLUMN_RE.fullmatch(name.strip())
            and name.casefold() not in IMAGE_COLUMNS
        ]
        json_column = lowered.get("captions")

        if not caption_columns and json_column is None:
            raise ValueError(
                "Could not find caption columns. Expected caption, caption_1..5, "
                "sentence_1..5, text, or a JSON 'captions' column."
            )

        for row in reader:
            raw_image = (row.get(image_column) or "").strip()
            if not raw_image:
                continue
            image_path = Path(raw_image)
            keys = {raw_image.casefold(), image_path.name.casefold(), image_path.stem.casefold()}

            captions: list[str] = []
            for column in caption_columns:
                value = _clean_caption(row.get(column) or "")
                if value:
                    captions.append(value)

            if json_column:
                raw = (row.get(json_column) or "").strip()
                if raw:
                    try:
                        parsed = json.loads(raw)
                    except json.JSONDecodeError:
                        parsed = [part for part in re.split(r"\s*\|\|\s*", raw) if part]
                    if isinstance(parsed, str):
                        parsed = [parsed]
                    if isinstance(parsed, list):
                        captions.extend(_clean_caption(str(item)) for item in parsed if str(item).strip())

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
