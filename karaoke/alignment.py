"""Bildet einen vom Nutzer eingefuegten Songtext auf die Whisper-Woerter ab.

Der eingefuegte Text ist massgeblich (Wortlaut und Zeilenumbrueche), die
Zeitstempel kommen von Whisper. Verglichen wird mit einem Sequenz-Alignment
(dynamische Programmierung) auf normalisierten Woertern. Es sucht die Zuordnung mit
den meisten Treffern ueber den ganzen Song und bevorzugt zusammenhaengende Treffer.
difflib.SequenceMatcher reicht dafuer nicht: Es verankert den laengsten gleichen Block
zuerst und ordnet bei wiederholten Refrains gern den falschen zu.

Aus der Zuordnung folgt:

- gleiche Woerter           -> Zeitstempel 1:1 uebernehmen
- ersetzte Bloecke          -> Zeitspanne des Whisper-Blocks auf die Textwoerter verteilen
- Woerter ohne Gegenstueck  -> in die Luecke zwischen den Nachbarn interpolieren
- ueberzaehlige Whisper-Woerter werden verworfen
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from statistics import median

import numpy as np

from .lyrics import Line, Word

# Angenommene Dauer pro Wort, wenn es keinerlei Anhaltspunkt gibt (Anfang/Ende des Songs)
GUESS_SECONDS_PER_WORD = 0.35
MIN_WORD_SECONDS = 0.02
# Ein einzelnes Textwort wird nie ueber eine Pause dieser Laenge hinweg gestreckt
MAX_GAP_INSIDE_WORD = 0.6
# Ein Textwort, das mehrere verhoerte Whisper-Woerter ersetzt, dauert hoechstens so lange
MAX_REPLACED_WORD_SECONDS = 2.0
# Liegen zwei Woerter derselben Zeile weiter auseinander, wurde eines falsch verankert
MAX_GAP_INSIDE_LINE = 4.0

_BRACKETS = re.compile(r"\[[^\]]*\]")
_SECTION_LABEL = re.compile(
    r"(verse|vers|strophe|chorus|refrain|bridge|intro|outro|pre-?chorus|hook|interlude|solo)"
    r"\s*\d*\s*[:.]?",
    re.IGNORECASE,
)


class AlignmentError(ValueError):
    pass


@dataclass(frozen=True)
class AlignmentResult:
    lines: list[Line]
    matched: int  # Textwoerter mit exaktem Whisper-Treffer
    total: int  # alle Textwoerter
    # je Textwort: wurde es exakt in der Aufnahme wiedergefunden?
    exact: list[bool] = field(default_factory=list)
    anchored: bool = False   # Zeilenzeiten aus einer Datenbank wurden als Anker genutzt
    repaired: int = 0        # Zeilen, die anhand der Anker neu gesetzt wurden
    offset: float = 0.0      # ermittelter Versatz zwischen Datenbank-Zeiten und Aufnahme

    @property
    def ratio(self) -> float:
        return self.matched / self.total if self.total else 0.0


def normalize(token: str) -> str:
    """Vergleichsform: Kleinbuchstaben, ohne Satzzeichen (Umlaute bleiben erhalten)."""
    folded = unicodedata.normalize("NFKC", token).casefold()
    return "".join(ch for ch in folded if ch.isalnum())


def parse_lyrics_text(text: str) -> list[list[str]]:
    """Zerlegt eingefuegten Text in Zeilen und Woerter.

    Abschnittsmarken wie "[Chorus]" oder "Strophe 2:" werden entfernt. Einzelne
    Satzzeichen ("-", "&") werden an das vorige Wort gehaengt, damit jedes Wort
    einen vergleichbaren Kern hat.
    """
    lines: list[list[str]] = []
    for raw in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        cleaned = _BRACKETS.sub(" ", raw).strip()
        if not cleaned or _SECTION_LABEL.fullmatch(cleaned):
            continue
        tokens: list[str] = []
        pending_prefix = ""
        for token in cleaned.split():
            if normalize(token):
                tokens.append(pending_prefix + token)
                pending_prefix = ""
            elif tokens:
                tokens[-1] = f"{tokens[-1]} {token}"
            else:
                pending_prefix += token + " "
        if tokens:
            lines.append(tokens)
    return lines


# Bonus fuer einen Treffer, der direkt an den vorigen anschliesst. Dadurch gewinnen ganze
# Wortfolgen gegen einzelne Allerweltswoerter ("the", "und"), die irgendwo auch passen.
RUN_BONUS = 0.5


def _matched_pairs(a: list[str], b: list[str]) -> list[tuple[int, int]]:
    """Beste monotone Zuordnung gleicher Woerter: Liste aus (Index in a, Index in b)."""
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return []
    ids: dict[str, int] = {}
    a_ids = np.array([ids.setdefault(token, len(ids)) for token in a], dtype=np.int32)
    b_ids = np.array([ids.setdefault(token, len(ids)) for token in b], dtype=np.int32)
    low = np.float32(-1e9)
    best = np.zeros((n + 1, m + 1), dtype=np.float32)   # beste Wertung fuer a[:i], b[:j]
    run = np.full((n + 1, m + 1), low, dtype=np.float32)  # dasselbe, wenn a[i-1] und b[j-1] ein Treffer sind
    for i in range(1, n + 1):
        equal = b_ids == a_ids[i - 1]
        candidate = 1.0 + np.maximum(best[i - 1, :-1], run[i - 1, :-1] + RUN_BONUS)
        run[i, 1:] = np.where(equal, candidate, low)
        best[i, 1:] = np.maximum.accumulate(np.maximum(best[i - 1, 1:], run[i, 1:]))
    pairs: list[tuple[int, int]] = []
    i, j = n, m
    in_run = False
    while i > 0 and j > 0:
        if in_run or (run[i, j] > low / 2 and run[i, j] == best[i, j]):
            pairs.append((i - 1, j - 1))
            # schloss dieser Treffer an einen Treffer direkt davor an?
            in_run = bool(run[i - 1, j - 1] > low / 2 and run[i, j] == run[i - 1, j - 1] + RUN_BONUS + 1.0)
            i, j = i - 1, j - 1
        elif best[i, j] == best[i - 1, j]:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def _opcodes(a: list[str], b: list[str]) -> list[tuple[str, int, int, int, int]]:
    """Zuordnung als Abschnitte wie bei difflib: equal, replace, delete, insert."""
    codes: list[tuple[str, int, int, int, int]] = []
    i = j = 0

    def gap(i2: int, j2: int) -> None:
        if i < i2 and j < j2:
            codes.append(("replace", i, i2, j, j2))
        elif i < i2:
            codes.append(("delete", i, i2, j, j))
        elif j < j2:
            codes.append(("insert", i, i, j, j2))

    for pi, pj in _matched_pairs(a, b):
        gap(pi, pj)
        if codes and codes[-1][0] == "equal" and codes[-1][2] == pi and codes[-1][4] == pj:
            tag, i1, _, j1, _ = codes[-1]
            codes[-1] = (tag, i1, pi + 1, j1, pj + 1)
        else:
            codes.append(("equal", pi, pi + 1, pj, pj + 1))
        i, j = pi + 1, pj + 1
    gap(len(a), len(b))
    return codes


def _spread(tokens: list[str], start: float, end: float) -> list[tuple[float, float]]:
    """Verteilt die Spanne [start, end] anteilig nach Wortlaenge auf die Woerter."""
    end = max(end, start)
    weights = [max(len(normalize(t)), 1) for t in tokens]
    total = float(sum(weights))
    spans: list[tuple[float, float]] = []
    cursor = start
    for weight in weights:
        length = (end - start) * weight / total
        spans.append((cursor, cursor + length))
        cursor += length
    return spans


def _map_onto_words(tokens: list[str], block: list[Word]) -> list[tuple[float, float]]:
    """Verteilt Textwoerter auf einen Block verhoerter Whisper-Woerter.

    Die Textwoerter bleiben dabei AN den Whisper-Woertern haengen und werden nie
    ueber die Pausen dazwischen gestreckt. Frueher wurde die ganze Spanne des Blocks
    gleichmaessig aufgeteilt; lag darin ein Instrumentalteil, dauerte ein Wort
    ploetzlich eine halbe Minute und die Anzeige blieb so lange stehen.
    """
    n, m = len(tokens), len(block)
    spans: list[tuple[float, float]] = []
    if n >= m:
        # mehrere Textwoerter teilen sich je ein Whisper-Wort
        groups: list[list[str]] = [[] for _ in range(m)]
        for i, token in enumerate(tokens):
            groups[i * m // n].append(token)
        for word, group in zip(block, groups):
            spans.extend(_spread(group, word.start, word.end))
        return spans
    # ein Textwort deckt mehrere Whisper-Woerter ab, endet aber vor der ersten Pause
    for i in range(n):
        first = i * m // n
        last = max(first, (i + 1) * m // n - 1)
        end = block[first].end
        for k in range(first, last):
            if block[k + 1].start - block[k].end >= MAX_GAP_INSIDE_WORD:
                break
            end = block[k + 1].end
        spans.append((block[first].start, min(end, block[first].start + MAX_REPLACED_WORD_SECONDS)))
    return spans


def _close_line_gaps(lines: list[Line], duration: float | None) -> list[Line]:
    """Holt versprengte Woerter einer Zeile zu den uebrigen.

    Fehlt dem eingefuegten Text ein gesungener Abschnitt oder verankert der Vergleich ein
    haeufiges Wort an der falschen Stelle, liegen Woerter derselben Zeile ploetzlich eine
    halbe Minute auseinander, und die Zeile bliebe so lange auf dem Bildschirm stehen.
    Die groesste zusammenhaengende Gruppe gilt als richtig; die anderen Woerter ruecken
    direkt davor bzw. dahinter.
    """
    result: list[Line] = []
    for index, line in enumerate(lines):
        clusters: list[list[Word]] = [[line[0]]] if line else []
        for previous, word in zip(line, line[1:]):
            if word.start - previous.end > MAX_GAP_INSIDE_LINE:
                clusters.append([])
            clusters[-1].append(word)
        if len(clusters) <= 1:
            result.append(line)
            continue
        sizes = [len(cluster) for cluster in clusters]
        keep = max(range(len(clusters)), key=lambda k: (sizes[k], k))  # bei Gleichstand die spaetere
        before = [w for cluster in clusters[:keep] for w in cluster]
        after = [w for cluster in clusters[keep + 1:] for w in cluster]
        core = clusters[keep]

        moved_before: list[Word] = []
        if before:
            lower = result[-1][-1].end if result else 0.0
            start = min(core[0].start, max(lower, core[0].start - len(before) * GUESS_SECONDS_PER_WORD))
            moved_before = [
                Word(w.text, round(a, 3), round(max(b, a + MIN_WORD_SECONDS), 3))
                for w, (a, b) in zip(before, _spread([w.text for w in before], start, core[0].start))
            ]
        moved_after: list[Word] = []
        if after:
            upper = lines[index + 1][0].start if index + 1 < len(lines) and lines[index + 1] else duration
            end = core[-1].end + len(after) * GUESS_SECONDS_PER_WORD
            if upper is not None:
                end = max(core[-1].end, min(end, upper))
            moved_after = [
                Word(w.text, round(a, 3), round(max(b, a + MIN_WORD_SECONDS), 3))
                for w, (a, b) in zip(after, _spread([w.text for w in after], core[-1].end, end))
            ]
        result.append(moved_before + core + moved_after)
    return result


def _remove_overlaps(lines: list[Line]) -> list[Line]:
    """Kein Wort endet nach dem Beginn des naechsten (auch nicht ueber Zeilengrenzen)."""
    flat = [word for line in lines for word in line]
    fixed: list[Word] = []
    for word, following in zip(flat, flat[1:] + [None]):
        end = word.end
        if following is not None and end > following.start:
            end = max(following.start, word.start + MIN_WORD_SECONDS)
        fixed.append(word if end == word.end else Word(word.text, word.start, round(end, 3)))
    result: list[Line] = []
    cursor = 0
    for line in lines:
        result.append(fixed[cursor:cursor + len(line)])
        cursor += len(line)
    return result


def align_lyrics(
    lyric_lines: list[list[str]],
    whisper_words: list[Word],
    duration: float | None = None,
) -> AlignmentResult:
    """Weist jedem Wort des eingefuegten Textes Start und Ende zu."""
    tokens = [token for line in lyric_lines for token in line]
    if not tokens:
        raise AlignmentError("Der eingefügte Songtext enthält keine Wörter.")
    if not whisper_words:
        raise AlignmentError("Whisper hat keine Wörter erkannt, der Text kann nicht ausgerichtet werden.")

    a = [normalize(t) for t in tokens]
    b = [normalize(w.text) for w in whisper_words]

    spans: list[tuple[float, float] | None] = [None] * len(tokens)
    matched = 0
    exact = [False] * len(tokens)
    prev_end = 0.0  # Ende des letzten bereits zeitlich festgelegten Wortes

    for tag, i1, i2, j1, j2 in _opcodes(a, b):
        if tag == "equal":
            for offset in range(i2 - i1):
                w = whisper_words[j1 + offset]
                spans[i1 + offset] = (w.start, w.end)
                exact[i1 + offset] = True
            matched += i2 - i1
            prev_end = whisper_words[j2 - 1].end
        elif tag == "replace":
            n, m = i2 - i1, j2 - j1
            block_start = whisper_words[j1].start
            block_end = whisper_words[j2 - 1].end
            if n == m:
                # gleich viele Woerter: vermutlich nur verhoert, Zeiten 1:1 behalten
                for offset in range(n):
                    w = whisper_words[j1 + offset]
                    spans[i1 + offset] = (w.start, w.end)
            else:
                block = whisper_words[j1:j2]
                for offset, span in enumerate(_map_onto_words(tokens[i1:i2], block)):
                    spans[i1 + offset] = span
            prev_end = max(prev_end, block_end)
        elif tag == "delete":
            n = i2 - i1
            guess = n * GUESS_SECONDS_PER_WORD
            if j1 < len(whisper_words):
                gap_end = whisper_words[j1].start
                # am Songanfang: direkt vor das erste erkannte Wort legen
                gap_start = prev_end if i1 > 0 else max(0.0, gap_end - guess)
            else:
                gap_start = prev_end
                gap_end = prev_end + guess
                if duration is not None:
                    gap_end = max(gap_start, min(gap_end, duration))
            # eine sehr lange Luecke (Instrumentalteil) nicht komplett mit Text fuellen
            if gap_end - gap_start > 2 * guess:
                gap_end = gap_start + guess
            for offset, span in enumerate(_spread(tokens[i1:i2], gap_start, gap_end)):
                spans[i1 + offset] = span
            prev_end = max(prev_end, gap_end)
        # "insert": Whisper-Woerter ohne Gegenstueck im Text -> verwerfen

    # Monotonie und Mindestdauer erzwingen
    words: list[Word] = []
    last_start = 0.0
    for token, span in zip(tokens, spans):
        assert span is not None
        start = max(span[0], last_start, 0.0)
        end = max(span[1], start + MIN_WORD_SECONDS)
        words.append(Word(text=token, start=round(start, 3), end=round(end, 3)))
        last_start = start

    lines: list[Line] = []
    cursor = 0
    for line in lyric_lines:
        if line:
            lines.append(words[cursor:cursor + len(line)])
            cursor += len(line)
    lines = _remove_overlaps(_close_line_gaps(lines, duration))
    return AlignmentResult(lines=lines, matched=matched, total=len(tokens), exact=exact)


# Fenster einer Zeile rund um ihre Ankerzeit
ANCHOR_BEFORE = 0.7
ANCHOR_AFTER = 0.3
# So weit vor ihrer Ankerzeit darf eine erkannte Zeile beginnen, ohne als falsch zu gelten
ANCHOR_START_TOLERANCE = 1.0
# Ist mindestens die Haelfte einer Zeile exakt wiedergefunden, gilt die Erkennung mehr als
# der Anker: Zeilen beginnen oft mit einem Auftakt vor der Zeit, die die Datenbank nennt.
ANCHOR_TRUSTED_TOLERANCE = 3.0
# Streuen die Abweichungen staerker, passen die Zeilenzeiten nicht zu dieser Aufnahme
MAX_ANCHOR_SPREAD = 1.0


def align_with_line_times(
    lyric_lines: list[list[str]],
    line_times: list[float],
    whisper_words: list[Word],
    duration: float | None = None,
    voiced=None,
) -> AlignmentResult:
    """Wie align_lyrics, nutzt aber bekannte Startzeiten der Zeilen als Anker.

    Die Wortzeiten kommen weiter aus der Aufnahme. Die Anker sorgen dafuer, dass jede
    Zeile in ihrem Zeitfenster bleibt, auch dort, wo Whisper nichts oder das Falsche
    erkannt hat. Vorher wird der Versatz zwischen den Zeiten aus der Datenbank und
    dieser Aufnahme bestimmt (andere Pressung, laengeres Intro). Passen die Zeiten gar
    nicht zur Aufnahme, bleibt es beim Ergebnis ohne Anker.
    """
    base = align_lyrics(lyric_lines, whisper_words, duration)
    if len(line_times) != len(base.lines):
        return base

    differences: list[float] = []
    cursor = 0
    for line, anchor in zip(base.lines, line_times):
        if base.exact[cursor]:
            differences.append(line[0].start - anchor)
        cursor += len(line)
    if len(differences) < max(3, len(base.lines) // 5):
        return base
    offset = median(differences)
    if median(abs(d - offset) for d in differences) > MAX_ANCHOR_SPREAD:
        return base
    starts = [anchor + offset for anchor in line_times]

    lines: list[Line] = []
    repaired = 0
    cursor = 0
    for index, line in enumerate(base.lines):
        low = max(0.0, starts[index] - ANCHOR_BEFORE)
        if index + 1 < len(starts):
            high = starts[index + 1] + ANCHOR_AFTER
        else:
            high = duration if duration is not None else line[-1].end + 5.0
        high = max(high, low + 0.5)
        flags = base.exact[cursor:cursor + len(line)]
        cursor += len(line)
        # Massgeblich ist der Zeilenanfang. Das Ende darf in die naechste Zeile hineinreichen:
        # gehaltene Schlusstoene sind normal und kein Zeichen fuer eine falsche Zuordnung.
        next_start = starts[index + 1] if index + 1 < len(starts) else high
        well_matched = sum(flags) * 2 >= len(flags)
        tolerance = ANCHOR_TRUSTED_TOLERANCE if well_matched else ANCHOR_START_TOLERANCE
        begins_here = starts[index] - tolerance <= line[0].start <= next_start
        if begins_here and any(flags):
            lines.append(line)
            continue
        repaired += 1
        tokens = [word.text for word in line]
        window = [w for w in whisper_words if low <= w.start < high]
        local = align_lyrics([tokens], window, duration) if window else None
        if local is not None and local.matched:
            candidate = local.lines[0]
        else:
            # Nichts Passendes erkannt. Am besten folgt der Text dem hoerbaren Gesang
            # zwischen dieser und der naechsten Ankerzeit; sonst ab der Ankerzeit verteilen.
            begin = max(0.0, starts[index])
            spans = None
            if voiced is not None:
                from .timing import spread_over_voice

                weights = [max(len(normalize(token)), 1) for token in tokens]
                spans = spread_over_voice(weights, begin, max(next_start, begin + 0.5), voiced)
            if spans is None:
                end = min(high - ANCHOR_AFTER, begin + len(tokens) * GUESS_SECONDS_PER_WORD)
                end = max(end, begin + MIN_WORD_SECONDS * len(tokens))
                spans = _spread(tokens, begin, end)
            candidate = [Word(token, a, b) for token, (a, b) in zip(tokens, spans)]
        fixed: Line = []
        for word in candidate:
            start = min(max(word.start, low), high - MIN_WORD_SECONDS)
            end = min(max(word.end, start + MIN_WORD_SECONDS), high)
            fixed.append(Word(word.text, round(start, 3), round(end, 3)))
        lines.append(fixed)
    return AlignmentResult(
        lines=_remove_overlaps(lines), matched=base.matched, total=base.total, exact=base.exact,
        anchored=True, repaired=repaired, offset=round(offset, 3),
    )
