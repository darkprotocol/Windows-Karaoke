"""Qwen-Merge mit gemocktem LLM: Korrekturen und Zeilenumbrueche per Index,
Zeitstempel bleiben unangetastet, ungueltige Antworten fuehren zum unkorrigierten Text."""

from __future__ import annotations

import json
import re

import pytest

from karaoke.llm_merge import (
    CHUNK_MAX_WORDS,
    LLMResponseError,
    build_messages,
    chunk_ranges,
    correct_and_split,
    extract_json_object,
    fallback_lines,
    parse_response,
)
from karaoke.lyrics import Word

from .conftest import evenly


class MockLLM:
    """Gibt vorbereitete Antworten zurueck und merkt sich die Anfragen."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages, max_tokens):
        self.calls.append(messages)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return reply(messages) if callable(reply) else reply


def reply(corrections=(), line_breaks=()):
    return json.dumps({
        "corrections": [{"i": i, "text": text} for i, text in corrections],
        "line_breaks": list(line_breaks),
    })


def times(lines):
    return [(w.start, w.end) for line in lines for w in line]


WORDS = evenly("hello dark nest my old trend I've come to talk")


def test_corrections_and_line_breaks_are_applied_by_index():
    llm = MockLLM(reply(corrections=[(1, "darkness"), (5, "friend")], line_breaks=[5, 9]))
    result = correct_and_split(WORDS, llm, "en")

    assert [[w.text for w in line] for line in result.lines] == [
        ["hello", "darkness", "nest", "my", "old", "friend"],
        ["I've", "come", "to", "talk"],
    ]
    assert result.stats.corrections == 2
    assert result.stats.chunks_failed == 0


def test_timestamps_are_never_changed():
    llm = MockLLM(reply(corrections=[(0, "Hello"), (5, "friend")], line_breaks=[2, 5, 9]))
    result = correct_and_split(WORDS, llm, "en")
    assert times(result.lines) == [(w.start, w.end) for w in WORDS]


def test_prompt_contains_indexed_words_but_no_timestamps():
    words = [Word("hello", 12.345, 12.789), Word("world", 14.111, 14.999)]
    messages = build_messages(words, 0, 2, "en")
    user = messages[-1]["content"]
    assert "0: hello" in user and "1: world" in user
    assert "(pause)" in user  # Luecke von ueber einer Sekunde wird nur als Pause markiert
    assert "Language of the lyrics: English" in user
    whole = " ".join(m["content"] for m in messages)
    for secret in ("12.345", "12.789", "14.111", "14.999"):
        assert secret not in whole


def test_invalid_json_falls_back_to_uncorrected_text():
    llm = MockLLM("Sure! Here are the corrected lyrics: hello darkness my old friend")
    result = correct_and_split(WORDS, llm, "en")

    assert [w.text for line in result.lines for w in line] == [w.text for w in WORDS]
    assert times(result.lines) == [(w.start, w.end) for w in WORDS]
    assert result.stats.chunks_failed == 1
    assert result.stats.corrections == 0
    assert len(llm.calls) == 2  # ein zweiter Versuch, dann Rueckfall
    assert result.lines == fallback_lines(WORDS)


def test_second_attempt_can_succeed():
    llm = MockLLM("not json", reply(corrections=[(1, "darkness")], line_breaks=[9]))
    result = correct_and_split(WORDS, llm, "en")
    assert result.stats.chunks_failed == 0
    assert result.lines[0][1].text == "darkness"


@pytest.mark.parametrize("bad", [
    reply(corrections=[(99, "x")], line_breaks=[9]),            # Index ausserhalb
    reply(corrections=[(1, "")], line_breaks=[9]),              # leerer Text
    reply(corrections=[(1, "a\nb")], line_breaks=[9]),          # Zeilenumbruch im Wort
    reply(corrections=[(1, "x" * 60)], line_breaks=[9]),        # viel zu lang
    reply(corrections=[(1, "a")], line_breaks=[42]),            # Umbruch ausserhalb
    '{"corrections": [{"i": "1", "text": "a"}], "line_breaks": [9]}',  # Index als Text
    '{"corrections": [{"i": 1.5, "text": "a"}], "line_breaks": [9]}',  # Index als Kommazahl
    '{"corrections": [{"i": true, "text": "a"}], "line_breaks": [9]}',
    '{"corrections": "none", "line_breaks": [9]}',
    '{"corrections": []}',                                      # line_breaks fehlt
    '[1, 2, 3]',
    '{"corrections": [{"i": 1, "text": "a"}, {"i": 1, "text": "b"}], "line_breaks": [9]}',
])
def test_any_invalid_answer_leaves_the_chunk_uncorrected(bad):
    result = correct_and_split(WORDS, MockLLM(bad), "en")
    assert result.stats.chunks_failed == 1
    assert [w.text for line in result.lines for w in line] == [w.text for w in WORDS]
    assert times(result.lines) == [(w.start, w.end) for w in WORDS]


def test_rewriting_most_words_is_rejected():
    everything = [(i, f"neu{i}") for i in range(len(WORDS))]
    result = correct_and_split(WORDS, MockLLM(reply(corrections=everything, line_breaks=[9])), "en")
    assert result.stats.chunks_failed == 1
    assert [w.text for line in result.lines for w in line] == [w.text for w in WORDS]


def test_think_block_and_code_fence_are_tolerated():
    wrapped = "<think>\n\n</think>\n\n```json\n" + reply(corrections=[(1, "darkness")], line_breaks=[4, 9]) + "\n```"
    result = correct_and_split(WORDS, MockLLM(wrapped), "en")
    assert result.stats.chunks_failed == 0
    assert result.lines[0][1].text == "darkness"
    assert [len(line) for line in result.lines] == [5, 5]

    # Denkblock, dessen oeffnendes Tag schon im Prompt stand
    assert extract_json_object('thinking...</think>{"a": 1}') == {"a": 1}


def test_missing_breaks_use_heuristic_but_keep_corrections():
    llm = MockLLM(reply(corrections=[(1, "darkness")], line_breaks=[]))
    result = correct_and_split(WORDS, llm, "en")
    assert result.stats.chunks_failed == 0
    assert result.stats.corrections == 1
    assert sum(len(line) for line in result.lines) == len(WORDS)


def test_overlong_lines_are_split():
    words = evenly(" ".join(f"w{i}" for i in range(40)))
    result = correct_and_split(words, MockLLM(reply(line_breaks=[39])), "en")
    assert max(len(line) for line in result.lines) <= 10
    assert times(result.lines) == [(w.start, w.end) for w in words]


def test_line_spanning_a_long_pause_is_split_at_the_pause():
    # das LLM fasst zwei Phrasen zusammen, obwohl dazwischen 1,5 s Pause liegen
    first = evenly("one two three four", start=1.0)
    second = evenly("five six seven", start=first[-1].end + 1.5)
    words = first + second
    result = correct_and_split(words, MockLLM(reply(line_breaks=[6])), "en")
    assert [[w.text for w in line] for line in result.lines] == [
        ["one", "two", "three", "four"], ["five", "six", "seven"],
    ]
    assert times(result.lines) == [(w.start, w.end) for w in words]


def test_refine_prefers_punctuation_near_the_middle():
    from karaoke.lyrics import refine_lines

    line = evenly("a b c d e, f g h i j k l")  # 12 Woerter ohne Pausen, Komma nach dem 5. Wort
    parts = refine_lines([line])
    assert [len(part) for part in parts] == [5, 7]
    assert [w for part in parts for w in part] == line
    short = evenly("only five words right here")
    assert refine_lines([short]) == [short]


def test_long_songs_are_chunked_and_indices_stay_global():
    words = evenly(" ".join(f"w{i}" for i in range(400)))

    def answer(messages):
        match = re.search(r"Valid indices: (\d+) to (\d+)", messages[-1]["content"])
        lo, hi = int(match.group(1)), int(match.group(2))
        return reply(corrections=[(lo, f"FIRST{lo}")], line_breaks=range(lo + 7, hi + 1, 8))

    llm = MockLLM(answer)
    result = correct_and_split(words, llm, "en")

    ranges = chunk_ranges(words)
    assert len(llm.calls) == len(ranges) > 1
    assert ranges[0][0] == 0 and ranges[-1][1] == 400
    assert all(hi - lo <= CHUNK_MAX_WORDS for lo, hi in ranges)
    assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))
    flat = [w for line in result.lines for w in line]
    assert len(flat) == 400
    assert times(result.lines) == [(w.start, w.end) for w in words]
    for lo, _hi in ranges:
        assert flat[lo].text == f"FIRST{lo}"
    assert result.stats.corrections == len(ranges)


def test_one_bad_chunk_does_not_spoil_the_others():
    words = evenly(" ".join(f"w{i}" for i in range(400)))
    calls = {"n": 0}

    def answer(messages):
        calls["n"] += 1
        match = re.search(r"Valid indices: (\d+) to (\d+)", messages[-1]["content"])
        lo, hi = int(match.group(1)), int(match.group(2))
        if lo == 0:
            return "kaputt"
        return reply(corrections=[(lo, "OK")], line_breaks=[hi])

    result = correct_and_split(words, MockLLM(answer), "en")
    assert result.stats.chunks_failed == 1
    assert result.stats.corrections == result.stats.chunks - 1
    assert result.lines[0][0].text == "w0"


def test_chunks_are_cut_at_the_longest_pause():
    words = evenly(" ".join(f"w{i}" for i in range(300)))
    # grosse Pause nach Wort 99
    shifted = [w if i < 100 else Word(w.text, w.start + 5, w.end + 5) for i, w in enumerate(words)]
    assert chunk_ranges(shifted)[0] == (0, 100)


def test_parse_response_returns_sorted_unique_breaks():
    corrections, breaks = parse_response('{"corrections": [], "line_breaks": [9, 3, 3, 6]}', 0, 10)
    assert corrections == {}
    assert breaks == [3, 6, 9]
    with pytest.raises(LLMResponseError):
        parse_response('{"corrections": [], "line_breaks": [10]}', 0, 10)
