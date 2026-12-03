"""Qwen-Schritt: Erkennungsfehler korrigieren und in singbare Zeilen teilen.

Grundsatz: Das LLM sieht und liefert NIE Zeitstempel. Es bekommt die Woerter
mit Index und antwortet mit striktem JSON:

    {"corrections": [{"i": 12, "text": "Herz"}], "line_breaks": [5, 11, 17]}

"corrections" ersetzt den Text genau eines Wortes, "line_breaks" nennt die
Indizes der jeweils letzten Woerter einer Zeile. Die Zeitstempel werden
ausschliesslich aus den Whisper-Woertern uebernommen. Ist die Antwort
ungueltig, bleibt der Abschnitt unkorrigiert und wird heuristisch umbrochen.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from .lyrics import (
    Line,
    Word,
    build_lines,
    heuristic_line_breaks,
    refine_lines,
)

CHUNK_TARGET_WORDS = 120
CHUNK_MAX_WORDS = 160
PAUSE_HINT_SECONDS = 0.6
MAX_CORRECTION_CHARS = 48
# Aendert das Modell mehr als diesen Anteil der Woerter, hat es den Text
# umgeschrieben statt korrigiert -> Antwort verwerfen.
MAX_CORRECTION_SHARE = 0.5
ATTEMPTS_PER_CHUNK = 2

LANGUAGE_NAMES = {
    "de": "German", "en": "English", "fr": "French", "es": "Spanish", "it": "Italian",
    "pt": "Portuguese", "nl": "Dutch", "sv": "Swedish", "da": "Danish", "no": "Norwegian",
    "fi": "Finnish", "pl": "Polish", "tr": "Turkish", "ru": "Russian", "ja": "Japanese",
    "ko": "Korean", "zh": "Chinese",
}

SYSTEM_PROMPT = """You are a careful song lyrics editor. You receive lyrics that a speech \
recognition model transcribed from an isolated singing voice. The input lists one word per \
line as "index: word". Lines like "(pause)" mark a silence in the singing and are not words.

Do two things:
1. Fix clear recognition errors: misheard words, wrong spelling, wrong capitalisation. \
Change a word only if you are confident. Keep the language of the lyrics, do not translate. \
Never add, delete, merge, split or reorder words. A correction replaces the text of exactly \
one index. Keep punctuation that is attached to the word.
2. Split the lyrics into singable karaoke lines of about 3 to 9 words, never more than 10. \
Break at phrase ends and rhymes. A "(pause)" almost always ends a line.

Answer with one JSON object and nothing else, no explanation and no Markdown:
{"corrections":[{"i":<index>,"text":"<corrected word>"}],"line_breaks":[<index>,...]}
"line_breaks" lists the index of the LAST word of every line, in ascending order. \
Use only indices from the input. If nothing needs correcting, use an empty "corrections" list."""


# Dasselbe als JSON-Schema. llama.cpp schraenkt die Antwort schon beim Erzeugen darauf ein;
# geprueft wird sie danach trotzdem (Indizes, Textlaenge, Anteil der Aenderungen).
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "corrections": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"i": {"type": "integer"}, "text": {"type": "string"}},
                "required": ["i", "text"],
            },
        },
        "line_breaks": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["corrections", "line_breaks"],
}


class LyricsLLM(Protocol):
    """Schlanke Schnittstelle zum Sprachmodell (in Tests gemockt)."""

    def complete(self, messages: list[dict[str, str]], max_tokens: int) -> str: ...


class LLMResponseError(ValueError):
    pass


@dataclass
class MergeStats:
    chunks: int = 0
    chunks_failed: int = 0
    corrections: int = 0
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunks": self.chunks,
            "chunks_failed": self.chunks_failed,
            "corrections": self.corrections,
            "errors": self.errors[:10],
        }


@dataclass
class MergeResult:
    lines: list[Line]
    stats: MergeStats


def chunk_ranges(
    words: list[Word],
    target: int = CHUNK_TARGET_WORDS,
    maximum: int = CHUNK_MAX_WORDS,
) -> list[tuple[int, int]]:
    """Teilt lange Texte in Abschnitte [lo, hi) und schneidet dabei an der laengsten Pause."""
    ranges: list[tuple[int, int]] = []
    lo = 0
    n = len(words)
    while lo < n:
        if n - lo <= maximum:
            ranges.append((lo, n))
            break
        window_start = lo + target // 2
        window_end = lo + maximum  # exklusiv; Schnitt NACH Index k
        best_k = lo + target - 1
        best_gap = -1.0
        for k in range(window_start, window_end):
            gap = words[k + 1].start - words[k].end
            if gap > best_gap:
                best_gap, best_k = gap, k
        ranges.append((lo, best_k + 1))
        lo = best_k + 1
    return ranges


def build_messages(words: list[Word], lo: int, hi: int, language: str | None) -> list[dict[str, str]]:
    """Baut die Chat-Nachrichten fuer einen Abschnitt. Enthaelt keine Zeitstempel."""
    rows: list[str] = []
    for i in range(lo, hi):
        rows.append(f"{i}: {words[i].text}")
        if i + 1 < hi and words[i + 1].start - words[i].end >= PAUSE_HINT_SECONDS:
            rows.append("(pause)")
    language_name = LANGUAGE_NAMES.get(language or "", language or "unknown")
    user = (
        f"Language of the lyrics: {language_name}\n"
        f"Valid indices: {lo} to {hi - 1}\n\n" + "\n".join(rows)
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def extract_json_object(text: str) -> Any:
    """Holt das JSON-Objekt aus der Modellantwort.

    Toleriert einen (leeren) <think>-Block und Markdown-Zaeune, sonst nichts.
    """
    cleaned = _THINK_BLOCK.sub("", text)
    if "</think>" in cleaned:  # Denkblock ohne oeffnendes Tag (steht im Prompt)
        cleaned = cleaned.split("</think>", 1)[1]
    cleaned = cleaned.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    if start < 0:
        raise LLMResponseError("Antwort enthält kein JSON-Objekt.")
    try:
        obj, _ = json.JSONDecoder().raw_decode(cleaned[start:])
    except json.JSONDecodeError as exc:
        raise LLMResponseError(f"Ungültiges JSON: {exc.msg}") from exc
    return obj


def parse_response(text: str, lo: int, hi: int) -> tuple[dict[int, str], list[int]]:
    """Validiert die Antwort fuer den Abschnitt [lo, hi) streng.

    Rueckgabe: (Korrekturen pro Index, sortierte Umbruch-Indizes).
    Jeder Verstoss fuehrt zu LLMResponseError, damit der Abschnitt unkorrigiert bleibt.
    """
    obj = extract_json_object(text)
    if not isinstance(obj, dict):
        raise LLMResponseError("JSON ist kein Objekt.")
    raw_corrections = obj.get("corrections", [])
    raw_breaks = obj.get("line_breaks")
    if not isinstance(raw_corrections, list):
        raise LLMResponseError("'corrections' ist keine Liste.")
    if not isinstance(raw_breaks, list):
        raise LLMResponseError("'line_breaks' fehlt oder ist keine Liste.")

    def check_index(value: Any, what: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise LLMResponseError(f"{what}: Index ist keine ganze Zahl.")
        if not lo <= value < hi:
            raise LLMResponseError(f"{what}: Index {value} liegt außerhalb von {lo}..{hi - 1}.")
        return value

    corrections: dict[int, str] = {}
    for item in raw_corrections:
        if not isinstance(item, dict):
            raise LLMResponseError("Korrektur ist kein Objekt.")
        index = check_index(item.get("i"), "Korrektur")
        text_value = item.get("text")
        if not isinstance(text_value, str):
            raise LLMResponseError("Korrektur ohne Text.")
        text_value = text_value.strip()
        if not text_value or len(text_value) > MAX_CORRECTION_CHARS or any(
            ch in text_value for ch in "\n\r\t"
        ):
            raise LLMResponseError(f"Korrektur für Index {index} hat ungültigen Text.")
        if index in corrections and corrections[index] != text_value:
            raise LLMResponseError(f"Widersprüchliche Korrekturen für Index {index}.")
        corrections[index] = text_value

    breaks = sorted({check_index(value, "Zeilenumbruch") for value in raw_breaks})
    return corrections, breaks


def _apply_chunk(
    words: list[Word], lo: int, hi: int, corrections: dict[int, str], breaks: list[int]
) -> tuple[list[Line], int]:
    """Setzt Korrekturen und Umbrueche um. Zeitstempel kommen unveraendert aus `words`."""
    changed = 0
    chunk: list[Word] = []
    for i in range(lo, hi):
        new_text = corrections.get(i)
        if new_text is not None and new_text != words[i].text:
            chunk.append(words[i].with_text(new_text))
            changed += 1
        else:
            chunk.append(words[i])
    local_breaks = [b - lo for b in breaks]
    if not local_breaks:
        local_breaks = heuristic_line_breaks(chunk)
    return refine_lines(build_lines(chunk, local_breaks)), changed


def fallback_lines(words: list[Word]) -> list[Line]:
    """Unkorrigierter Text, nur heuristisch umbrochen (ohne LLM)."""
    return build_lines(words, heuristic_line_breaks(words))


def correct_and_split(
    words: list[Word],
    llm: LyricsLLM,
    language: str | None = None,
    progress: Callable[[float], None] | None = None,
) -> MergeResult:
    """Laesst das LLM Abschnitt fuer Abschnitt korrigieren und umbrechen."""
    stats = MergeStats()
    lines: list[Line] = []
    ranges = chunk_ranges(words)
    for number, (lo, hi) in enumerate(ranges):
        stats.chunks += 1
        messages = build_messages(words, lo, hi, language)
        max_tokens = 256 + 12 * (hi - lo)
        chunk_lines: list[Line] | None = None
        last_error = ""
        for _attempt in range(ATTEMPTS_PER_CHUNK):
            try:
                raw = llm.complete(messages, max_tokens)
                corrections, breaks = parse_response(raw, lo, hi)
                real_changes = sum(1 for i, t in corrections.items() if t != words[i].text)
                if real_changes > MAX_CORRECTION_SHARE * (hi - lo):
                    raise LLMResponseError(
                        f"{real_changes} von {hi - lo} Wörtern geändert, das ist keine Korrektur mehr."
                    )
                chunk_lines, changed = _apply_chunk(words, lo, hi, corrections, breaks)
                stats.corrections += changed
                break
            except LLMResponseError as exc:
                last_error = str(exc)
        if chunk_lines is None:
            stats.chunks_failed += 1
            stats.errors.append(f"Abschnitt {number + 1}: {last_error}")
            chunk_lines = fallback_lines(words[lo:hi])
        lines.extend(chunk_lines)
        if progress:
            progress((number + 1) / len(ranges))
    return MergeResult(lines=lines, stats=stats)
