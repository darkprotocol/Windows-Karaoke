from __future__ import annotations

import json

import numpy as np
import pytest

from karaoke.config import load_settings, read_env_file
from karaoke.demo import FIXTURE_PATH, demo_duration, demo_lyrics_document, demo_notes, render_demo_audio
from karaoke.lyrics import (
    LyricsValidationError,
    Word,
    build_lines,
    heuristic_line_breaks,
    lines_to_document,
    validate_document,
    words_from_whisper,
)
from karaoke.pipeline.transcribe import loudest_window

from .conftest import evenly, words


# ------------------------------------------------------------------ lyrics

def test_words_from_whisper_flattens_strips_and_orders():
    result = {"segments": [
        {"words": [{"word": " Hello", "start": 1.0, "end": 1.5}, {"word": " ", "start": 1.5, "end": 1.6}]},
        {"words": [{"word": " world", "start": 1.4, "end": 2.0}, {"word": "bad", "start": None, "end": 3}]},
        {},
    ]}
    assert words_from_whisper(result) == [Word("Hello", 1.0, 1.5), Word("world", 1.4, 2.0)]
    assert words_from_whisper({}) == []


def test_heuristic_breaks_at_pauses_punctuation_and_length():
    ws = words(("Hello", 0, 0.4), ("you.", 0.5, 0.9), ("And", 1.0, 1.4), ("now", 1.5, 1.9), ("we", 4.0, 4.4), ("go", 4.5, 4.9))
    assert heuristic_line_breaks(ws) == [1, 3, 5]
    long = evenly(" ".join(["wort"] * 30))
    lines = build_lines(long, heuristic_line_breaks(long))
    assert sum(len(line) for line in lines) == 30
    assert max(len(line) for line in lines) <= 8


def test_document_has_line_times_from_words():
    doc = lines_to_document([words(("a", 1.0, 1.2), ("b", 1.3, 1.9))], "de", "whisper")
    assert doc["lines"][0]["start"] == 1.0 and doc["lines"][0]["end"] == 1.9
    assert doc["language"] == "de" and doc["version"] == 1


def test_validate_document_normalises_and_sorts():
    raw = {"language": "de", "source": "whisper", "lines": [
        {"words": [{"text": " später ", "start": 5, "end": 6}]},
        {"words": []},
        {"start": 99, "end": 99, "words": [{"text": "b", "start": 1.5, "end": 2}, {"text": "a", "start": 1, "end": 1.4}]},
    ]}
    doc = validate_document(raw, keep={"llm": {"chunks": 1}})
    assert [[w["text"] for w in line["words"]] for line in doc["lines"]] == [["a", "b"], ["später"]]
    assert doc["lines"][0]["start"] == 1.0 and doc["lines"][0]["end"] == 2.0
    assert doc["edited"] is True and doc["llm"] == {"chunks": 1}


@pytest.mark.parametrize("raw", [
    None,
    {"lines": "x"},
    {"lines": [{"words": [{"text": "", "start": 0, "end": 1}]}]},
    {"lines": [{"words": [{"text": "a", "start": 2, "end": 1}]}]},
    {"lines": [{"words": [{"text": "a", "start": -1, "end": 1}]}]},
    {"lines": [{"words": [{"text": "a", "start": "0", "end": 1}]}]},
    {"lines": [{"words": [{"text": "a", "start": float("nan"), "end": 1}]}]},
    {"lines": [{"words": [{"text": "a", "start": True, "end": 1}]}]},
    {"lines": [{"words": ["a"]}]},
])
def test_validate_document_rejects_bad_input(raw):
    with pytest.raises(LyricsValidationError):
        validate_document(raw)


# ------------------------------------------------------------------ config

def test_env_file_parsing(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        '# Kommentar\nHOST=0.0.0.0\nPORT = 9000  # Hinweis\nLLM_MODEL="unsloth/klein"\n'
        "export LLM_ENABLED=0\nLEER=\n",
        encoding="utf-8",
    )
    assert read_env_file(env) == {
        "HOST": "0.0.0.0", "PORT": "9000", "LLM_MODEL": "unsloth/klein", "LLM_ENABLED": "0", "LEER": "",
    }
    settings = load_settings(env={}, env_file=env)
    assert (settings.host, settings.port, settings.llm_model, settings.llm_enabled) == (
        "0.0.0.0", 9000, "unsloth/klein", False,
    )
    # echte Umgebungsvariablen haben Vorrang, leere Werte fallen auf den Standard zurueck
    settings = load_settings(env={"PORT": "8123", "HOST": ""}, env_file=env)
    assert settings.port == 8123 and settings.host == "0.0.0.0"


def test_defaults(tmp_path):
    settings = load_settings(env={}, env_file=tmp_path / "fehlt.env")
    assert settings.host == "127.0.0.1" and settings.port == 8080
    assert (settings.llm_model, settings.llm_file) == ("unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q4_K_M.gguf")
    assert settings.llm_path.name == "Qwen3.5-9B-Q4_K_M.gguf" and settings.llm_path.parent.name == "unsloth__Qwen3.5-9B-GGUF"
    assert settings.whisper_model == "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
    assert (settings.whisper_device, settings.whisper_compute, settings.llm_gpu) == ("cpu", "int8", "auto")
    assert settings.demucs_model == "htdemucs_ft"
    assert settings.model_dir("a/b").name == "a__b"


# -------------------------------------------------------------------- demo

def test_demo_fixture_matches_generator():
    assert json.loads(FIXTURE_PATH.read_text(encoding="utf-8")) == demo_lyrics_document()


def test_demo_lyrics_follow_the_notes():
    doc = demo_lyrics_document()
    assert len(doc["lines"]) == 16
    assert " ".join(w["text"] for w in doc["lines"][0]["words"]) == "Bruder Jakob,"
    assert " ".join(w["text"] for w in doc["lines"][4]["words"]) == "Hörst du nicht die Glocken?"
    flat = [w for line in doc["lines"] for w in line["words"]]
    note_starts = {note["start"] for note in demo_notes()}
    assert all(w["start"] in note_starts for w in flat)
    assert all(a["end"] <= b["start"] for a, b in zip(flat, flat[1:]))
    assert flat[-1]["end"] < demo_duration()


def test_demo_audio_is_stereo_and_not_clipping():
    vocals, backing = render_demo_audio()
    assert vocals.shape == backing.shape and vocals.shape[0] == 2
    assert abs(vocals.shape[1] / 44100 - demo_duration()) < 0.01
    assert 0.05 < float(np.abs(vocals).max()) < 1.0
    assert float(np.abs(vocals + backing).max()) < 1.0
    # vor dem ersten Wort ist die Gesangsspur still
    assert float(np.abs(vocals[:, : int(4.7 * 44100)]).max()) == 0.0


# ------------------------------------------------------- Sprach-Ausschnitt

def test_loudest_window_finds_the_singing():
    rate = 100
    audio = np.zeros(120 * rate, dtype=np.float32)
    audio[70 * rate: 95 * rate] = 0.5  # "Gesang" von Sekunde 70 bis 95
    window = loudest_window(audio, rate, seconds=30)
    assert window.shape[0] == 30 * rate
    assert float(np.abs(window).sum()) == pytest.approx(0.5 * 25 * rate)
    short = np.ones(10 * rate, dtype=np.float32)
    assert loudest_window(short, rate, seconds=30) is short
