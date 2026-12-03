"""Beispielsong: "Bruder Jakob" (Volkslied, gemeinfrei), komplett selbst erzeugt.

Aus einer einzigen Notenliste entstehen
- der Songtext mit exakten Wort-Zeitstempeln (fixtures/demo_song/lyrics.json) und
- zwei synthetische Tonspuren: "Gesang" (Melodie) und Instrumental (Begleitung).

So laesst sich der Player ohne Modelle und ohne fremde Audiodatei ansehen.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from .config import ROOT, Settings
from .db import Database
from .lyrics import Word, lines_to_document

log = logging.getLogger(__name__)

DEMO_ID = "demo"
FIXTURE_PATH = ROOT / "fixtures" / "demo_song" / "lyrics.json"

RATE = 44100
BEAT = 0.6  # Sekunden pro Viertel (100 bpm)
INTRO_BEATS = 8
BREAK_BEATS = 8
OUTRO_BEATS = 4

# Eine Phrase = Liste aus (Tonhoehe als MIDI-Nummer, Laenge in Vierteln).
PHRASES = [
    [(60, 1), (62, 1), (64, 1), (60, 1)],
    [(64, 1), (65, 1), (67, 2)],
    [(67, 0.5), (69, 0.5), (67, 0.5), (65, 0.5), (64, 1), (60, 1)],
    [(60, 1), (55, 1), (60, 2)],
]

# Silben passend zu den Noten; ein "-" am Ende heisst: das Wort geht weiter.
VERSES = [
    ("de", [
        ["Bru-", "der", "Ja-", "kob,"],
        ["schläfst", "du", "noch?"],
        ["Hörst", "du", "nicht", "die", "Glo-", "cken?"],
        ["Ding,", "dang,", "dong."],
    ]),
    ("fr", [
        ["Frè-", "re", "Jac-", "ques,"],
        ["dor-", "mez-", "vous?"],
        ["Son-", "nez", "les", "ma-", "ti-", "nes!"],
        ["Ding,", "daing,", "dong."],
    ]),
]


def demo_notes() -> list[dict[str, Any]]:
    """Alle Melodienoten mit Zeit, Tonhoehe, Silbe, Zeilen- und Strophennummer."""
    notes: list[dict[str, Any]] = []
    beat = float(INTRO_BEATS)
    line = 0
    for verse_index, (_language, syllable_lines) in enumerate(VERSES):
        for phrase, syllables in zip(PHRASES, syllable_lines):
            for _repeat in range(2):  # jede Phrase wird zweimal gesungen
                for (pitch, length), syllable in zip(phrase, syllables):
                    notes.append({
                        "start": round(beat * BEAT, 3),
                        "end": round((beat + length) * BEAT, 3),
                        "pitch": pitch,
                        "syllable": syllable,
                        "line": line,
                    })
                    beat += length
                line += 1
        if verse_index < len(VERSES) - 1:
            beat += BREAK_BEATS
    return notes


def demo_duration() -> float:
    return demo_notes()[-1]["end"] + OUTRO_BEATS * BEAT


def demo_lyrics_document() -> dict[str, Any]:
    """Der Songtext im selben Format, das die Pipeline erzeugt."""
    lines: dict[int, list[Word]] = {}
    text, start = "", 0.0
    for note in demo_notes():
        if not text:
            start = note["start"]
        syllable = note["syllable"]
        text += syllable.rstrip("-")
        if not syllable.endswith("-"):
            # das Wort endet kurz vor der naechsten Note
            lines.setdefault(note["line"], []).append(
                Word(text=text, start=start, end=round(note["end"] - 0.04, 3))
            )
            text = ""
    ordered = [lines[key] for key in sorted(lines)]
    return lines_to_document(ordered, "de", "demo", {"demo": True})


def _frequency(pitch: float) -> float:
    return 440.0 * 2.0 ** ((pitch - 69) / 12.0)


def _tone(pitch: float, seconds: float, harmonics: list[float], attack: float, release: float,
          vibrato: float = 0.0) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    phase = 2 * np.pi * _frequency(pitch) * t
    if vibrato:
        phase = phase + vibrato * np.sin(2 * np.pi * 5.5 * t)
    wave = sum(amp * np.sin((k + 1) * phase) for k, amp in enumerate(harmonics))
    envelope = np.minimum(1.0, t / attack) * np.minimum(1.0, (seconds - t) / release)
    return (wave * np.clip(envelope, 0.0, 1.0)).astype(np.float32)


def _add(track: np.ndarray, start: float, tone: np.ndarray, gain: float) -> None:
    begin = int(start * RATE)
    end = min(len(track), begin + len(tone))
    if end > begin:
        track[begin:end] += gain * tone[: end - begin]


def render_demo_audio() -> tuple[np.ndarray, np.ndarray]:
    """Erzeugt (Gesang, Instrumental) als float32-Stereo mit 44,1 kHz."""
    total = int(demo_duration() * RATE)
    vocals = np.zeros(total, dtype=np.float32)
    backing = np.zeros(total, dtype=np.float32)

    # "Gesang": Melodie mit obertonreichem, leicht vibrierendem Klang
    for note in demo_notes():
        length = note["end"] - note["start"]
        _add(vocals, note["start"],
             _tone(note["pitch"], length - 0.03, [1.0, 0.5, 0.33, 0.2, 0.1], 0.03, 0.08, vibrato=0.25),
             0.22)

    # Begleitung: Bass im Wechsel C/G, weicher C-Dur-Akkord pro Takt, Becken auf den Zwischenzeiten
    rng = np.random.default_rng(7)
    beats = int(round(demo_duration() / BEAT))
    for beat in range(beats):
        start = beat * BEAT
        bass = 36 if beat % 2 == 0 else 43
        _add(backing, start, _tone(bass, BEAT * 0.9, [1.0, 0.4, 0.15], 0.01, 0.25), 0.3)
        if beat % 4 == 0:
            for pitch in (60, 64, 67):
                _add(backing, start, _tone(pitch, BEAT * 3.9, [1.0, 0.15], 0.15, 0.8), 0.07)
        hat = rng.standard_normal(int(0.05 * RATE)).astype(np.float32)
        hat *= np.linspace(1.0, 0.0, len(hat), dtype=np.float32) ** 3
        _add(backing, start + BEAT / 2, hat, 0.06)

    # Im Vorspiel und im Zwischenspiel spielt die Begleitung die erste Phrase an
    lines_per_verse = 2 * len(PHRASES)
    first_verse_end = [n for n in demo_notes() if n["line"] == lines_per_verse - 1][-1]["end"]
    for base in (0.0, first_verse_end):
        beat = 0.0
        for pitch, length in PHRASES[0] + PHRASES[0]:
            _add(backing, base + beat * BEAT,
                 _tone(pitch + 12, length * BEAT * 0.8, [1.0, 0.3], 0.005, 0.3), 0.1)
            beat += length

    def stereo(mono: np.ndarray, left: float, right: float) -> np.ndarray:
        return np.stack([mono * left, mono * right]).astype(np.float32)

    return stereo(vocals, 1.0, 0.9), stereo(backing, 0.9, 1.0)


def install_demo(db: Database, settings: Settings) -> bool:
    """Legt den Beispielsong einmalig in der Bibliothek an."""
    from .pipeline.ffmpeg import encode_m4a, write_wav
    from .pipeline.runner import INSTRUMENTAL_FILE, LYRICS_FILE, VOCALS_FILE

    marker = settings.data_dir / ".demo-installed"
    if marker.exists() or db.get_song(DEMO_ID) is not None:
        return False
    song_dir = settings.songs_dir / DEMO_ID
    work = song_dir / "work"
    try:
        work.mkdir(parents=True, exist_ok=True)
        vocals, backing = render_demo_audio()
        write_wav(work / "vocals.wav", vocals, RATE)
        write_wav(work / "instrumental.wav", backing, RATE)
        encode_m4a(work / "vocals.wav", song_dir / VOCALS_FILE, bitrate="160k")
        encode_m4a(work / "instrumental.wav", song_dir / INSTRUMENTAL_FILE, bitrate="160k")
        if FIXTURE_PATH.is_file():
            shutil.copyfile(FIXTURE_PATH, song_dir / LYRICS_FILE)
        else:
            (song_dir / LYRICS_FILE).write_text(
                json.dumps(demo_lyrics_document(), ensure_ascii=False, indent=1), encoding="utf-8"
            )
        db.create_song(
            title="Bruder Jakob (Beispiel)",
            artist="Volkslied, synthetisch erzeugt",
            song_id=DEMO_ID,
            status="done",
            language="de",
            duration=round(demo_duration(), 3),
            is_demo=1,
        )
        marker.write_text("1", encoding="utf-8")
        return True
    except Exception:
        log.exception("Der Beispielsong konnte nicht angelegt werden.")
        shutil.rmtree(song_dir, ignore_errors=True)
        return False
    finally:
        shutil.rmtree(work, ignore_errors=True)
