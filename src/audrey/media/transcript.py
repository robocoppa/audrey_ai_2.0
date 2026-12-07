"""Saved transcript text and exact character ranges from the worker's segments."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

TIMING_SUFFIX = ".transcript.timing.json"
MAX_TIMING_SPANS = 16_384
MAX_TIMING_BYTES = 1_048_576


@dataclass(frozen=True, slots=True)
class TranscriptSpan:
    start: int
    end: int
    seconds: float


def hhmmss(seconds: float) -> str:
    total = max(0, int(seconds))
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}"


def render_transcript(
    segments: list[dict], duration_s: float | None, *, on_source_timeline: bool,
) -> tuple[str, str | None]:
    """Keep the plain-text artifact and record speech offsets before joining lines."""
    lines = []
    spans = []
    offset = 0
    last_seconds = 0.0
    timed = on_source_timeline and len(segments) <= MAX_TIMING_SPANS
    for segment in segments:
        seconds = segment["t_start"]
        speech = segment["text"].strip()
        if not speech:
            continue
        finite = math.isfinite(seconds)
        prefix = f"[{hhmmss(seconds)}] " if finite else ""
        start = offset + len(prefix)
        end = start + len(speech)
        lines.append(prefix + speech)
        offset = end + 1  # Separator in the joined transcript.
        timed = timed and finite and seconds >= last_seconds and (
            not duration_s or seconds < duration_s
        )
        if timed:
            spans.append((start, end, seconds))
            last_seconds = seconds
    text = "\n".join(lines)
    if not timed or not spans:
        return text, None
    metadata = json.dumps(
        {"text_sha256": hashlib.sha256(text.encode()).hexdigest(), "spans": spans},
        separators=(",", ":"), allow_nan=False,
    )
    return text, metadata if len(metadata) <= MAX_TIMING_BYTES else None


def transcript_spans(text: str, metadata: str) -> tuple[TranscriptSpan, ...]:
    """Fail closed if the map cannot be tied to the current saved transcript."""
    try:
        payload = json.loads(metadata)
        if not isinstance(payload, dict) or payload.get("text_sha256") != hashlib.sha256(text.encode()).hexdigest():
            return ()
        entries = payload.get("spans")
        if not isinstance(entries, list) or not 0 < len(entries) <= MAX_TIMING_SPANS:
            return ()
        spans = []
        last_end, last_seconds = 0, 0.0
        for entry in entries:
            if not isinstance(entry, list) or len(entry) != 3:
                return ()
            start, end, seconds = entry
            if (
                type(start) is not int or type(end) is not int or not last_end <= start < end <= len(text)
                or type(seconds) not in {float, int} or not math.isfinite(seconds) or seconds < last_seconds
            ):
                return ()
            separator = "\n" if spans else ""
            prefix = f"{separator}[{hhmmss(seconds)}] "
            if text[last_end:start] != prefix:
                return ()
            spans.append(TranscriptSpan(start, end, float(seconds)))
            last_end, last_seconds = end, seconds
        return tuple(spans) if text[last_end:] in {"", "\n"} else ()
    except (ValueError, OverflowError, RecursionError):
        return ()
