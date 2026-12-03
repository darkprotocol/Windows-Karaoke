"""Wortzeiten an der Gesangsspur ausrichten, damit die Anzeige nicht "haengt"."""

from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from karaoke.alignment import align_lyrics
from karaoke.api import create_app
from karaoke.db import Database
from karaoke.jobs import JobWorker
from karaoke.lyrics import Word
from karaoke.pipeline.fake import FakeLLM, FakeSeparator, fake_deps
from karaoke.pipeline.ffmpeg import write_wav
from karaoke.pipeline.interfaces import PipelineDeps, Transcript
from karaoke.timing import (
    FRAME_SECONDS,
    remove_word_bursts,
    snap_words_to_voice,
    uncovered_singing_seconds,
    voiced_clips,
    voiced_frames,
)

RATE = 16000


def signal(*voiced_spans: tuple[float, float], seconds: float = 6.0) -> np.ndarray:
    """Stille mit Ton in den angegebenen Zeitabschnitten."""
    t = np.arange(int(seconds * RATE)) / RATE
    tone = 0.3 * np.sin(2 * np.pi * 220 * t)
    mask = np.zeros_like(t, dtype=bool)
    for start, end in voiced_spans:
        mask |= (t >= start) & (t < end)
    return (tone * mask).astype(np.float32)


def mask(*voiced_spans: tuple[float, float], seconds: float = 6.0) -> np.ndarray:
    return voiced_frames(signal(*voiced_spans, seconds=seconds), RATE)


def test_voiced_frames_follow_the_singing():
    voiced = mask((1.0, 2.0), seconds=3.0)
    assert len(voiced) == int(3.0 / FRAME_SECONDS)
    assert not voiced[: int(0.9 / FRAME_SECONDS)].any()
    assert voiced[int(1.1 / FRAME_SECONDS): int(1.9 / FRAME_SECONDS)].all()
    assert not voiced[int(2.1 / FRAME_SECONDS):].any()
    assert not voiced_frames(np.zeros(RATE, dtype=np.float32), RATE).any()  # stumme Spur


def test_silence_before_the_first_note_is_removed_from_the_word():
    # Whisper laesst das Wort bei 0,2 s beginnen, gesungen wird erst ab 1,0 s
    words, changed = snap_words_to_voice([Word("Hello", 0.2, 1.8)], mask((1.0, 2.0)))
    assert changed == 1
    assert words[0].text == "Hello"
    assert words[0].start == pytest.approx(0.94, abs=0.05)
    assert words[0].end == 1.8


def test_silence_after_the_last_note_is_removed_from_the_word():
    words, changed = snap_words_to_voice([Word("long", 1.2, 4.0)], mask((1.0, 2.0)))
    assert changed == 1
    assert words[0].start == 1.2
    assert words[0].end == pytest.approx(2.15, abs=0.06)


def test_held_notes_and_small_gaps_are_left_alone():
    held = Word("Reasooon", 1.0, 4.5)
    words, changed = snap_words_to_voice([held, Word("x", 4.6, 4.9)], mask((0.9, 5.0)))
    assert changed == 0 and words[0] is held
    # 0,15 s Stille am Anfang ist normal und wird nicht angefasst
    words, changed = snap_words_to_voice([Word("ok", 0.85, 1.5)], mask((1.0, 2.0)))
    assert changed == 0


def test_word_entirely_in_silence_is_left_alone():
    word = Word("ghost", 3.0, 3.5)
    words, changed = snap_words_to_voice([word], mask((1.0, 2.0)))
    assert changed == 0 and words[0] is word


def test_word_stretched_over_a_long_pause_moves_behind_the_pause():
    # kurzer Atmer bei 0,1 s, dann 1,7 s Stille, gesungen wird ab 2,0 s
    words, changed = snap_words_to_voice([Word("And", 0.0, 2.8)], mask((0.1, 0.3), (2.0, 3.0)))
    assert changed == 1
    assert words[0].start == pytest.approx(1.94, abs=0.05)
    assert words[0].end == 2.8


def test_order_and_text_are_preserved():
    original = [Word("a", 0.2, 1.3), Word("b", 0.4, 1.6), Word("c", 1.6, 1.9)]
    words, _ = snap_words_to_voice(original, mask((1.0, 2.0)))
    assert [w.text for w in words] == ["a", "b", "c"]
    assert all(b.start >= a.start for a, b in zip(words, words[1:]))
    assert all(w.end > w.start for w in words)
    # ohne verwertbare Gesangsspur passiert nichts
    same, changed = snap_words_to_voice(original, np.zeros(0, dtype=bool))
    assert same == original and changed == 0


# ---------------------------------------- gesungene Abschnitte und Abdeckung

def test_voiced_clips_merge_short_pauses_and_add_padding():
    clips = voiced_clips(mask((1.0, 2.0), (2.5, 3.0), (10.0, 12.0), (20.0, 20.1), seconds=25.0))
    # der 0,1-s-Knackser bei 20 s entfaellt
    assert [t for clip in clips for t in clip] == pytest.approx([0.7, 3.3, 9.7, 12.3], abs=0.05)
    assert voiced_clips(np.zeros(100, dtype=bool)) == []


def test_uncovered_singing_counts_only_real_gaps():
    voiced = mask((1.0, 9.0), seconds=10.0)
    everywhere = [Word("w", 1.0 + i, 1.8 + i) for i in range(8)]
    assert uncovered_singing_seconds(everywhere, voiced) == 0.0
    only_start = [Word("w", 1.0, 1.8)]
    assert uncovered_singing_seconds(only_start, voiced) == pytest.approx(6.9, abs=0.15)
    assert uncovered_singing_seconds([], voiced) == pytest.approx(8.0, abs=0.1)


def test_word_bursts_are_removed_but_fast_singing_stays():
    slow = [Word(f"s{i}", i * 0.5, i * 0.5 + 0.4) for i in range(8)]
    fast = [Word(f"f{i}", 10 + i * 0.2, 10 + i * 0.2 + 0.18) for i in range(20)]      # 5 Woerter/s: moeglich
    burst = [Word(f"b{i}", 20 + i * 0.08, 20 + i * 0.08 + 0.07) for i in range(40)]  # 12 Woerter/s: unmoeglich
    tail = [Word("end", 30.0, 30.5)]
    kept, removed = remove_word_bursts(slow + fast + burst + tail)
    assert removed == 40
    assert [w.text for w in kept] == [w.text for w in slow + fast + tail]
    assert remove_word_bursts(slow) == (slow, 0)


# ------------------------------------------------- Alignment ueber Pausen

WHISPER_WITH_BREAK = [
    Word("same", 0.5, 0.9),
    Word("xa", 1.0, 1.4), Word("xb", 1.5, 1.9),
    # hier liegen 30 s Instrumentalteil
    Word("xc", 32.0, 32.4), Word("xd", 32.5, 32.9),
    Word("end", 33.0, 33.4),
]


@pytest.mark.parametrize("lyric_lines", [
    [["same", "one", "two", "three"], ["four", "five", "end"]],   # mehr Textwoerter als erkannt
    [["same", "one", "two"], ["three", "end"]],                    # weniger Textwoerter als erkannt
])
def test_misheard_block_is_not_stretched_across_an_instrumental_break(lyric_lines):
    aligned = [w for line in align_lyrics(lyric_lines, WHISPER_WITH_BREAK).lines for w in line]
    middle = aligned[1:-1]
    assert max(w.end - w.start for w in middle) <= 1.0
    assert not any(w.start < 2.0 and w.end > 31.0 for w in middle)
    assert all(1.0 <= w.start <= 1.9 or 32.0 <= w.start <= 32.9 for w in middle)
    assert all(b.start >= a.start for a, b in zip(aligned, aligned[1:]))


def test_one_line_never_stays_on_screen_across_an_instrumental_break():
    # Dieselbe Lage, aber der eingefuegte Text hat dort keinen Zeilenumbruch: Die Zeile
    # wuerde 33 s stehen bleiben. Die kleinere Wortgruppe rueckt deshalb zur groesseren.
    lines = align_lyrics([["same", "one", "two", "three", "four", "five", "end"]], WHISPER_WITH_BREAK).lines
    (line,) = lines
    assert [w.text for w in line] == ["same", "one", "two", "three", "four", "five", "end"]
    assert line[-1].end - line[0].start < 6.0
    assert (line[0].start, line[0].end) == (0.5, 0.9)  # die groessere Gruppe behaelt ihre Zeiten
    assert all(b.start >= a.start for a, b in zip(line, line[1:]))
    assert all(w.end > w.start for w in line)


def test_stray_words_are_pulled_to_their_line_without_passing_the_neighbours():
    whisper = [
        Word("alpha", 10.0, 10.4), Word("beta", 10.5, 10.9), Word("gamma", 11.0, 11.4),
        Word("delta", 40.0, 40.4),   # gehoert laut Text noch zur ersten Zeile, liegt aber 29 s spaeter
        Word("omega", 41.0, 41.4),
    ]
    lines = align_lyrics([["alpha", "beta", "gamma", "delta"], ["omega"]], whisper).lines
    first, second = lines
    assert [(w.start, w.end) for w in first[:3]] == [(10.0, 10.4), (10.5, 10.9), (11.0, 11.4)]
    assert 11.4 <= first[3].start < first[3].end <= 12.0   # direkt hinter die Gruppe geholt
    assert (second[0].start, second[0].end) == (41.0, 41.4)


def test_aligned_words_never_overlap():
    whisper = [Word("a", 1.0, 2.5), Word("b", 2.0, 2.4), Word("c", 2.3, 3.0), Word("d", 3.0, 3.4)]
    lines = align_lyrics([["a", "b"], ["c", "d"]], whisper).lines
    flat = [w for line in lines for w in line]
    assert all(first.end <= second.start + 0.021 for first, second in zip(flat, flat[1:]))
    assert all(w.end > w.start for w in flat)
    assert [len(line) for line in lines] == [2, 2]


def test_one_text_word_replacing_many_heard_words_stays_short():
    whisper = [Word("go", 1.0, 1.3)] + [Word(f"x{i}", 2.0 + i * 0.5, 2.4 + i * 0.5) for i in range(20)] + [Word("stop", 13.0, 13.3)]
    aligned = [w for line in align_lyrics([["go", "yeah", "stop"]], whisper).lines for w in line]
    assert aligned[1].end - aligned[1].start <= 2.0


def test_many_missing_words_stay_near_the_recognised_ones():
    whisper = [Word("first", 1.0, 1.4), Word("zz", 10.0, 10.4), Word("last", 40.0, 40.4)]
    lyric = ["first"] + [f"w{i}" for i in range(8)] + ["last"]
    aligned = [w for line in align_lyrics([lyric], whisper).lines for w in line]
    assert max(w.end - w.start for w in aligned) <= 1.0
    assert all(10.0 <= w.start <= 10.4 for w in aligned[1:-1])


# ------------------------------------------------------ im ganzen Ablauf

def test_pipeline_snaps_word_times_but_keeps_the_raw_transcript(settings):
    class Transcriber:
        def transcribe(self, wav, language):
            # Whisper-typisch: das erste Wort beginnt lange vor dem ersten Ton (bei 3 s)
            return Transcript(language="en", words=[Word("Hello", 1.0, 3.6), Word("world", 3.7, 4.3)])

    db = Database(settings.db_path)
    worker = JobWorker(db, settings, PipelineDeps(separator=FakeSeparator, transcriber=Transcriber, llm=FakeLLM))
    song = db.create_song(title="Stille", original_filename="s.wav", source_file="source.wav")
    folder = settings.songs_dir / song["id"]
    folder.mkdir(parents=True)
    audio = signal((3.0, 5.0), seconds=6.0)
    write_wav(folder / "source.wav", np.stack([audio, audio]), RATE)
    worker.enqueue(song["id"])
    worker.process(db.claim_next_job())

    job = db.latest_job(song["id"])
    assert db.get_song(song["id"])["status"] == "done", job["error"]
    lyrics = json.loads((folder / "lyrics.json").read_text(encoding="utf-8"))
    transcript = json.loads((folder / "transcript.json").read_text(encoding="utf-8"))
    first = lyrics["lines"][0]["words"][0]
    assert first["text"] == "Hello" and first["start"] == pytest.approx(2.94, abs=0.08) and first["end"] == 3.6
    assert lyrics["lines"][0]["words"][1] == {"text": "world", "start": 3.7, "end": 4.3}
    assert lyrics["timing_snapped"] == 1
    assert transcript["words"][0] == {"text": "Hello", "start": 1.0, "end": 3.6}  # roh erhalten
    assert "1 Wortzeiten an den Gesang angepasst" in job["steps"][3]["detail"]


def test_client_log_endpoint(settings, caplog):
    with TestClient(create_app(settings, deps=fake_deps(), start_worker=False)) as client:
        with caplog.at_level("INFO", logger="karaoke.api"):
            ok = client.post("/api/log", json={"source": "player", "event": "Zeit\nsteht", "data": {"ms": 900}})
        assert ok.status_code == 204
        assert any("Meldung von player: Zeit steht" in r.getMessage() and '"ms": 900' in r.getMessage()
                   for r in caplog.records)
        assert client.post("/api/log", json={"source": "../x", "event": "a"}).status_code == 422
        assert client.post("/api/log", json={"source": "player", "event": "x" * 100}).status_code == 422
