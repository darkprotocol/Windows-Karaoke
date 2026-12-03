"""Wort-Zeitstempel an der isolierten Gesangsspur ausrichten.

Whisper schlaegt die Stille vor einem Einsatz gern dem ersten Wort zu: Das Wort
"beginnt" dann eine Sekunde vor dem ersten Ton, und im Player bleibt die
Markierung so lange darauf stehen. Weil die Gesangsspur vorliegt, laesst sich
das pruefen: Wo niemand singt, kann kein Wort liegen.

Der Text wird hier nie veraendert, nur Start und Ende eines Wortes rueckt
naeher an den hoerbaren Gesang.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .lyrics import Word

FRAME_SECONDS = 0.02
# Schwelle relativ zum lauten Gesang (95. Perzentil): darunter gilt ein Abschnitt als still
RELATIVE_THRESHOLD = 0.08
MIN_LEADING_SILENCE = 0.25   # erst ab so viel Stille am Wortanfang wird der Start verschoben
MIN_TRAILING_SILENCE = 0.5   # erst ab so viel Stille am Wortende wird das Ende vorgezogen
MIN_INNER_SILENCE = 1.0      # so lange Stille mitten im Wort: das Wort liegt dahinter
PAD_BEFORE = 0.06            # kleiner Vorlauf vor dem ersten Ton
PAD_AFTER = 0.15             # Ausklang nach dem letzten Ton
MIN_WORD_SECONDS = 0.08


def voiced_frames(samples: np.ndarray, rate: int) -> np.ndarray:
    """Bool-Feld je 20 ms: wird in diesem Abschnitt gesungen?"""
    size = int(rate * FRAME_SECONDS)
    count = len(samples) // size
    if count == 0:
        return np.zeros(0, dtype=bool)
    frames = samples[: count * size].astype(np.float64).reshape(count, size)
    rms = np.sqrt((frames ** 2).mean(axis=1))
    peak = float(rms.max())
    if peak <= 1e-4:  # praktisch stumme Spur: keine Aussage moeglich
        return np.zeros(count, dtype=bool)
    # "Laut" bemisst sich nur an den Abschnitten mit Signal. Ueber die ganze Spur gerechnet
    # waere der Wert bei wenig Gesang (kurzer Einwurf in einem langen Stueck) gleich null.
    loud = float(np.percentile(rms[rms > peak * 0.02], 90))
    # ueber drei Abschnitte glaetten, damit einzelne Knackser nicht als Gesang zaehlen
    smooth = np.convolve(rms, np.ones(3) / 3, mode="same")
    return smooth > loud * RELATIVE_THRESHOLD


def voiced_frames_from_wav(path: Path) -> np.ndarray:
    from .pipeline.ffmpeg import read_wav

    audio, rate = read_wav(path)
    return voiced_frames(audio.mean(axis=0), rate)


def _snap(start: float, end: float, voiced: np.ndarray) -> tuple[float, float]:
    a = int(start / FRAME_SECONDS)
    b = min(len(voiced), max(a + 1, int(round(end / FRAME_SECONDS))))
    segment = voiced[a:b]
    if segment.size == 0 or not segment.any():
        return start, end  # im ganzen Wort kein Gesang: keine Grundlage fuer eine Korrektur

    indices = np.flatnonzero(segment)
    first, last = int(indices[0]), int(indices[-1]) + 1

    # Lange Stille mitten im Wort: der hoerbare Teil dahinter ist das Wort,
    # davor war nur ein Atmer oder ein Rest aus der Begleitung.
    gaps = np.flatnonzero(np.diff(indices) * FRAME_SECONDS >= MIN_INNER_SILENCE)
    if gaps.size:
        first = int(indices[gaps[-1] + 1])

    new_start, new_end = start, end
    if first * FRAME_SECONDS >= MIN_LEADING_SILENCE:
        new_start = (a + first) * FRAME_SECONDS - PAD_BEFORE
    if (len(segment) - last) * FRAME_SECONDS >= MIN_TRAILING_SILENCE:
        new_end = (a + last) * FRAME_SECONDS + PAD_AFTER
    new_start = max(start, new_start)
    new_end = min(end, max(new_end, new_start + MIN_WORD_SECONDS))
    return new_start, new_end


def snap_words_to_voice(words: list[Word], voiced: np.ndarray) -> tuple[list[Word], int]:
    """Rueckt Wortgrenzen an den hoerbaren Gesang. Rueckgabe: (Woerter, Anzahl geaenderter)."""
    if voiced.size == 0 or not voiced.any():
        return list(words), 0
    result: list[Word] = []
    changed = 0
    last_start = 0.0
    for word in words:
        start, end = _snap(word.start, word.end, voiced)
        start = max(start, last_start)  # Reihenfolge der Woerter bleibt erhalten
        end = max(end, start + MIN_WORD_SECONDS) if end < start + MIN_WORD_SECONDS else end
        start, end = round(start, 3), round(end, 3)
        if (start, end) != (word.start, word.end):
            changed += 1
            result.append(Word(text=word.text, start=start, end=end))
        else:
            result.append(word)
        last_start = start
    return result, changed


# --------------------------------------------------------------------------
# Hilfen fuer die Texterkennung: wo wird gesungen, und wie gut deckt ein
# Transkript diesen Gesang ab?

BURST_MIN_WORDS = 10       # so viele Woerter in Folge ...
BURST_WORDS_PER_SECOND = 7  # ... schneller als das kann niemand singen


def voiced_clips(
    voiced: np.ndarray, merge_gap: float = 1.0, pad: float = 0.3, min_length: float = 0.4
) -> list[tuple[float, float]]:
    """Gesungene Abschnitte als (Start, Ende) in Sekunden.

    Kurze Pausen werden ueberbrueckt, jeder Abschnitt bekommt etwas Vor- und Nachlauf.
    """
    raw: list[list[float]] = []
    start = None
    for i in range(len(voiced) + 1):
        active = bool(voiced[i]) if i < len(voiced) else False
        if active and start is None:
            start = i
        elif not active and start is not None:
            raw.append([start * FRAME_SECONDS, i * FRAME_SECONDS])
            start = None
    merged: list[list[float]] = []
    for a, b in raw:
        if merged and a - merged[-1][1] < merge_gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    total = len(voiced) * FRAME_SECONDS
    clips: list[list[float]] = []
    for a, b in merged:
        if b - a < min_length:
            continue
        a, b = max(0.0, a - pad), min(total, b + pad)
        if clips and a <= clips[-1][1]:
            clips[-1][1] = max(clips[-1][1], b)
        else:
            clips.append([a, b])
    return [(round(a, 2), round(b, 2)) for a, b in clips]


def spread_over_voice(
    weights: list[int], start: float, end: float, voiced: np.ndarray
) -> list[tuple[float, float]] | None:
    """Verteilt Woerter ueber den hoerbaren Gesang zwischen `start` und `end`.

    Jedes Wort bekommt den Anteil der gesungenen Zeit, der seiner Laenge entspricht;
    Pausen im Gesang bleiben frei. Rueckgabe None, wenn dort kaum gesungen wird.
    """
    a = max(0, int(start / FRAME_SECONDS))
    b = min(len(voiced), int(end / FRAME_SECONDS))
    segment = voiced[a:b]
    if segment.size == 0 or segment.sum() * FRAME_SECONDS < 0.15 * len(weights):
        return None
    cumulative = np.concatenate([[0], np.cumsum(segment)])
    total_voiced = float(cumulative[-1])
    total_weight = float(sum(weights))
    spans: list[tuple[float, float]] = []
    done = 0.0
    for weight in weights:
        low_target = done / total_weight * total_voiced
        high_target = (done + weight) / total_weight * total_voiced
        low_index = int(np.searchsorted(cumulative, low_target, side="right")) - 1
        high_index = int(np.searchsorted(cumulative, high_target, side="left"))
        spans.append(((a + low_index) * FRAME_SECONDS, (a + max(high_index, low_index + 1)) * FRAME_SECONDS))
        done += weight
    return spans


def uncovered_singing_seconds(words: list[Word], voiced: np.ndarray, minimum: float = 1.0) -> float:
    """Sekunden Gesang, in denen (mit 0,3 s Toleranz) kein Wort liegt, nur Luecken ab `minimum`."""
    covered = np.zeros(len(voiced), dtype=bool)
    for word in words:
        a = max(0, int((word.start - 0.3) / FRAME_SECONDS))
        covered[a: int((word.end + 0.3) / FRAME_SECONDS) + 1] = True
    total, run = 0.0, 0
    for flag in list(voiced & ~covered) + [False]:
        if flag:
            run += 1
        else:
            if run * FRAME_SECONDS >= minimum:
                total += run * FRAME_SECONDS
            run = 0
    return total


def remove_word_bursts(words: list[Word]) -> tuple[list[Word], int]:
    """Entfernt Wortschwaelle, die schneller sind, als ein Mensch singen kann.

    Whisper gibt nach einem Aussetzer manchmal Dutzende Woerter in wenigen Sekunden aus,
    meist Wiederholungen. Auf dem Bildschirm waeren sie ohnehin nicht lesbar.
    """
    kept: list[Word] = []
    removed = 0
    i = 0
    while i < len(words):
        j = i + BURST_MIN_WORDS
        if j <= len(words) and words[j - 1].end - words[i].start < BURST_MIN_WORDS / BURST_WORDS_PER_SECOND:
            while j < len(words) and words[j].end - words[i].start < (j + 1 - i) / BURST_WORDS_PER_SECOND:
                j += 1
            removed += j - i
            i = j
        else:
            kept.append(words[i])
            i += 1
    return kept, removed
