"""Songtext online suchen (LRCLIB) und mit Zeilenzeiten ausrichten. Ohne Netzwerk:
die Antworten des Dienstes sind nachgebaut."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.parse

import pytest
from fastapi.testclient import TestClient

from karaoke.alignment import align_lyrics, align_with_line_times
from karaoke.api import create_app
from karaoke.db import Database
from karaoke.jobs import JobWorker
from karaoke.lyrics import Word
from karaoke.pipeline import lyrics_lookup
from karaoke.pipeline.fake import FAKE_TEXT, FakeDownloader, FakeLLM, FakeSeparator, FakeTranscriber
from karaoke.pipeline.interfaces import FoundLyrics, PipelineDeps
from karaoke.pipeline.lyrics_lookup import (
    LrclibFinder,
    choose_result,
    clean_title,
    parse_lrc,
    query_candidates,
)

from .conftest import make_wav_bytes


# ------------------------------------------------------- Titel und Anfragen

@pytest.mark.parametrize("raw, expected", [
    ("Bruder Jakob (Official Video)", "Bruder Jakob"),
    ("Bruder Jakob [HD] (Lyrics)", "Bruder Jakob"),
    ("Bruder Jakob (Remastered 2011)", "Bruder Jakob"),
    ("(Ich bin) Bruder Jakob", "(Ich bin) Bruder Jakob"),   # Klammer gehoert zum Titel
    ("Bruder_Jakob.mp3", "Bruder Jakob"),
    ("Volkschor - Bruder Jakob | Kinderlieder TV", "Volkschor - Bruder Jakob"),
    ('"Bruder Jakob" ', "Bruder Jakob"),
])
def test_clean_title(raw, expected):
    assert clean_title(raw) == expected


def test_query_candidates_prefer_artist_from_the_title():
    assert query_candidates("Volkschor - Bruder Jakob (Official Video)", "KinderliederVEVO") == [
        ("Volkschor", "Bruder Jakob"),
        ("KinderliederVEVO", "Volkschor - Bruder Jakob"),
        ("", "Volkschor - Bruder Jakob"),
    ]
    assert query_candidates("Bruder Jakob", "") == [("", "Bruder Jakob")]
    assert query_candidates("Bruder Jakob", "Volkschor") == [("Volkschor", "Bruder Jakob"), ("", "Bruder Jakob")]


def test_parse_lrc():
    text = "[ti:Titel]\n[00:04.80] Bruder Jakob\n[00:07.2]Bruder Jakob\n[00:09.60]\n[01:02.50][00:12.00] Schläfst du noch\nohne Zeit\n"
    assert parse_lrc(text) == [
        (4.8, "Bruder Jakob"), (7.2, "Bruder Jakob"), (12.0, "Schläfst du noch"), (62.5, "Schläfst du noch"),
    ]
    assert parse_lrc("") == []


# --------------------------------------------------- Auswahl des Treffers

def item(**fields):
    base = {"trackName": "Bruder Jakob", "artistName": "Volkschor", "duration": 50.0, "instrumental": False,
            "plainLyrics": "Bruder Jakob\nSchläfst du noch", "syncedLyrics": "[00:04.80] Bruder Jakob\n[00:09.60] Schläfst du noch"}
    base.update(fields)
    return base


def test_matching_entry_with_line_times_is_used():
    found = choose_result([item()], "Bruder Jakob", "Volkschor", 50.4)
    assert found.text == "Bruder Jakob\nSchläfst du noch"
    assert found.line_times == [4.8, 9.6]
    assert (found.track, found.artist, found.source) == ("Bruder Jakob", "Volkschor", "lrclib")


def test_entry_with_fitting_length_wins_over_other_versions():
    results = [item(duration=180.0, plainLyrics="Live-Fassung"), item(duration=51.0), item(duration=20.0)]
    found = choose_result(results, "Bruder Jakob", "Volkschor", 50.4)
    assert found.duration == 51.0 and found.line_times == [4.8, 9.6]


def test_different_length_gives_text_without_line_times():
    # gleiche Musik in anderer Fassung: der Text stimmt, die Zeiten nicht
    found = choose_result([item(duration=95.0)], "Bruder Jakob", "Volkschor", 50.4)
    assert found.line_times is None and found.text == "Bruder Jakob\nSchläfst du noch"


@pytest.mark.parametrize("results, title, artist, duration", [
    ([item(instrumental=True)], "Bruder Jakob", "Volkschor", 50.0),
    ([item(trackName="Ein ganz anderes Lied")], "Bruder Jakob", "Volkschor", 50.0),
    ([item(artistName="Heavy Metal Band")], "Bruder Jakob", "Volkschor", 50.0),
    ([item(plainLyrics="", syncedLyrics="")], "Bruder Jakob", "Volkschor", 50.0),
    ([item(duration=200.0)], "Bruder Jakob", "", 50.0),   # ohne Interpret und andere Laenge: zu unsicher
    ([], "Bruder Jakob", "Volkschor", 50.0),
])
def test_unsuitable_entries_are_rejected(results, title, artist, duration):
    assert choose_result(results, title, artist, duration) is None


def test_finder_asks_lrclib_and_falls_back_to_looser_queries(monkeypatch):
    requests = []

    def fake_urlopen(request, timeout):
        query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(request.full_url).query))
        requests.append((request.full_url.split("?")[0], query, request.get_header("User-agent"), timeout))
        hit = [item()] if query.get("artist_name") == "Volkschor" else []
        return io.BytesIO(json.dumps(hit).encode("utf-8"))

    monkeypatch.setattr(lyrics_lookup.urllib.request, "urlopen", fake_urlopen)
    found = LrclibFinder().find("Volkschor - Bruder Jakob (Official Video)", "", 50.0)
    assert found is not None and found.line_times == [4.8, 9.6]
    assert requests[0][0] == "https://lrclib.net/api/search"
    assert requests[0][1] == {"track_name": "Bruder Jakob", "artist_name": "Volkschor"}
    assert requests[0][2] == "karaoke-local/0.1" and len(requests) == 1

    requests.clear()
    assert LrclibFinder().find("Unbekanntes Lied", "Niemand", 50.0) is None
    assert [r[1] for r in requests] == [
        {"track_name": "Unbekanntes Lied", "artist_name": "Niemand"}, {"track_name": "Unbekanntes Lied"},
    ]


def test_finder_survives_network_errors(monkeypatch):
    def broken(request, timeout):
        raise urllib.error.URLError("kein Netz")

    monkeypatch.setattr(lyrics_lookup.urllib.request, "urlopen", broken)
    assert LrclibFinder().find("Bruder Jakob", "Volkschor", 50.0) is None


# ------------------------------------------------- Ausrichten mit Ankern

LINES = [["la", "la", "hey"], ["mitten", "im", "lied"], ["la", "la", "hey"], ["und", "zum", "schluss"]]


def heard(*lines_at: tuple[int, float]) -> list[Word]:
    """Whisper-Woerter fuer die angegebenen Zeilen, jeweils ab der genannten Zeit."""
    words = []
    for index, start in lines_at:
        for position, token in enumerate(LINES[index]):
            words.append(Word(token, start + position * 0.5, start + position * 0.5 + 0.4))
    return words


def test_anchors_put_a_missed_line_at_its_time():
    # Whisper hat die erste Zeile (bei 10 s) verpasst; ohne Anker landet sie direkt vor Zeile 2
    whisper = heard((1, 20.0), (2, 30.0), (3, 40.0))
    plain = align_lyrics(LINES, whisper).lines
    assert plain[0][0].start > 18.0

    result = align_with_line_times(LINES, [10.0, 20.0, 30.0, 40.0], whisper, duration=45.0)
    assert result.anchored and result.repaired == 1
    assert 9.3 <= result.lines[0][0].start <= 10.5 and result.lines[0][-1].end <= 20.3
    # die erkannten Zeilen behalten ihre Wortzeiten aus der Aufnahme
    assert [(w.start, w.end) for w in result.lines[1]] == [(20.0, 20.4), (20.5, 20.9), (21.0, 21.4)]
    flat = [w for line in result.lines for w in line]
    assert all(b.start >= a.end - 1e-9 for a, b in zip(flat, flat[1:]))


def test_anchors_correct_a_repeated_line_matched_to_the_wrong_place():
    # Der Refrain kommt zweimal, erkannt wurde nur der zweite. difflib ordnet ihn dem ersten zu.
    lines = [LINES[0], LINES[2], LINES[1], LINES[3]]          # Refrain, Refrain, Mitte, Schluss
    whisper = heard((0, 12.0), (1, 30.0), (3, 40.0))          # nur EIN Refrain erkannt (bei 12 s)
    result = align_with_line_times(lines, [4.0, 12.0, 30.0, 40.0], whisper, duration=45.0)
    assert result.anchored
    first, second = result.lines[0], result.lines[1]
    assert first[-1].end <= 12.3 and first[0].start >= 3.3      # erster Refrain in seinem Fenster
    assert 11.3 <= second[0].start <= 13.0                       # zweiter dort, wo er gesungen wird
    assert [w.text for line in result.lines for w in line] == [t for line in lines for t in line]


def test_well_recognised_line_with_an_upbeat_is_not_moved_to_its_anchor():
    # Zeile 2 wird komplett erkannt, beginnt aber 1,6 s vor der Zeit aus der Datenbank (Auftakt)
    whisper = heard((0, 10.0), (1, 18.4), (2, 30.0), (3, 40.0))
    result = align_with_line_times(LINES, [10.0, 20.0, 30.0, 40.0], whisper, duration=45.0)
    assert result.anchored and result.repaired == 0
    assert [(w.start, w.end) for w in result.lines[1]] == [(18.4, 18.8), (18.9, 19.3), (19.4, 19.8)]


def test_held_last_note_reaching_into_the_next_line_is_not_a_fault():
    # das letzte Wort jeder Zeile wird 1,5 s in die naechste Zeile hinein gehalten
    whisper = []
    for index, start in ((0, 10.0), (1, 20.0), (2, 30.0), (3, 40.0)):
        tokens = LINES[index]
        whisper += [Word(tokens[0], start, start + 0.4), Word(tokens[1], start + 0.5, start + 0.9),
                    Word(tokens[2], start + 1.0, start + 9.5)]
    whisper[2] = Word("hey", 11.0, 21.5)   # ragt ueber den Anker der zweiten Zeile (20 s) hinaus
    result = align_with_line_times(LINES, [10.0, 20.0, 30.0, 40.0], whisper, duration=60.0)
    assert result.anchored and result.repaired == 0
    assert result.lines[0][0].start == 10.0 and result.lines[1][0].start == 20.0


def test_unrecognised_line_follows_the_audible_singing():
    import numpy as np

    from karaoke.timing import FRAME_SECONDS

    whisper = heard((1, 20.0), (2, 30.0), (3, 40.0))       # erste Zeile (Anker 10 s) nicht erkannt
    voiced = np.zeros(int(50 / FRAME_SECONDS), dtype=bool)
    voiced[int(12.0 / FRAME_SECONDS): int(15.0 / FRAME_SECONDS)] = True   # gesungen wird 12 bis 15 s
    for start in (20.0, 30.0, 40.0):
        voiced[int(start / FRAME_SECONDS): int((start + 1.5) / FRAME_SECONDS)] = True
    result = align_with_line_times(LINES, [10.0, 20.0, 30.0, 40.0], whisper, duration=50.0, voiced=voiced)
    first = result.lines[0]
    assert first[0].start == pytest.approx(12.0, abs=0.05)    # nicht starr ab 10 s, sondern mit dem Gesang
    assert first[-1].end == pytest.approx(15.0, abs=0.05)
    assert all(b.start >= a.end - 1e-9 for a, b in zip(first, first[1:]))


def test_constant_offset_between_database_and_recording_is_detected():
    whisper = heard((0, 13.0), (1, 23.0), (2, 33.0), (3, 43.0))   # Aufnahme 3 s spaeter als die Datenbank
    result = align_with_line_times(LINES, [10.0, 20.0, 30.0, 40.0], whisper, duration=50.0)
    assert result.anchored and result.offset == pytest.approx(3.0) and result.repaired == 0
    assert [line[0].start for line in result.lines] == [13.0, 23.0, 33.0, 43.0]


def test_line_times_that_do_not_fit_are_ignored():
    whisper = heard((0, 10.0), (1, 20.0), (2, 30.0), (3, 40.0))
    nonsense = [1.0, 50.0, 3.0, 90.0]
    result = align_with_line_times(LINES, nonsense, whisper, duration=50.0)
    assert not result.anchored
    assert [line[0].start for line in result.lines] == [10.0, 20.0, 30.0, 40.0]
    # falsche Anzahl an Zeiten: ebenfalls ohne Anker
    assert not align_with_line_times(LINES, [10.0, 20.0], whisper).anchored


# ------------------------------------------------------ im ganzen Ablauf

class Finder:
    """Nachgebaute Songtext-Suche, die ihre Aufrufe zaehlt."""

    def __init__(self, found):
        self.found = found
        self.calls = []

    def find(self, title, artist, duration):
        self.calls.append((title, artist, round(duration or 0)))
        if isinstance(self.found, Exception):
            raise self.found
        return self.found


def make_worker(settings, finder, llm_log):
    class LLM(FakeLLM):
        def __enter__(self):
            llm_log.append("load")
            return self

    deps = PipelineDeps(separator=FakeSeparator, transcriber=FakeTranscriber, llm=LLM,
                        downloader=FakeDownloader, lyrics_finder=lambda: finder)
    db = Database(settings.db_path)
    return db, JobWorker(db, settings, deps)


def add_song(db, settings, **fields):
    song = db.create_song(title="Mein Lied", artist="Ich", original_filename="a.wav", source_file="source.wav", **fields)
    folder = settings.songs_dir / song["id"]
    folder.mkdir(parents=True)
    (folder / "source.wav").write_bytes(make_wav_bytes(seconds=12))
    return song, folder


def run(db, worker, song_id):
    worker.enqueue(song_id)
    worker.process(db.claim_next_job())
    return db.get_song(song_id), db.latest_job(song_id)


def test_found_lyrics_replace_recognition_and_skip_the_llm(settings):
    # der Attrappen-Transkriptor "hoert" FAKE_TEXT; der gefundene Text ist derselbe in schoener Schreibweise
    text = "Dies ist nur ein Test,\nohne echte Modelle!"
    finder = Finder(FoundLyrics(text=text, track="Mein Lied", artist="Ich", duration=12.0))
    llm_log: list[str] = []
    db, worker = make_worker(settings, finder, llm_log)
    song, folder = add_song(db, settings, lyrics_lookup=1)
    song, job = run(db, worker, song["id"])

    assert song["status"] == "done", job["error"]
    doc = json.loads((folder / "lyrics.json").read_text(encoding="utf-8"))
    assert doc["source"] == "lrclib"
    assert [[w["text"] for w in line["words"]] for line in doc["lines"]] == [
        ["Dies", "ist", "nur", "ein", "Test,"], ["ohne", "echte", "Modelle!"],
    ]
    assert doc["lookup"]["track"] == "Mein Lied" and doc["alignment"]["matched"] == 8
    assert finder.calls == [("Mein Lied", "Ich", 12)]
    assert llm_log == []                                    # Qwen wurde nicht gebraucht
    assert "Songtext von LRCLIB (Ich – Mein Lied), 100% der Wörter direkt gefunden" in job["steps"][3]["detail"]

    # beim erneuten Aufbereiten wird nicht noch einmal online gefragt
    run(db, worker, song["id"])
    assert len(finder.calls) == 1 and (folder / "found_lyrics.json").is_file()


def test_found_lyrics_of_another_song_are_discarded(settings):
    finder = Finder(FoundLyrics(text="Völlig anderer Text\nder gar nicht passt\nzu dieser Aufnahme hier", track="Falsch"))
    llm_log: list[str] = []
    db, worker = make_worker(settings, finder, llm_log)
    song, folder = add_song(db, settings, lyrics_lookup=1)
    song, job = run(db, worker, song["id"])
    doc = json.loads((folder / "lyrics.json").read_text(encoding="utf-8"))
    assert doc["source"] == "whisper+llm" and llm_log == ["load"]
    assert "passte nicht zur Aufnahme" in job["steps"][3]["detail"]
    assert not (folder / "found_lyrics.json").exists()


@pytest.mark.parametrize("found, expected_note", [
    (None, "online kein Songtext gefunden"),
    (RuntimeError("Dienst nicht erreichbar"), "online kein Songtext gefunden"),
])
def test_nothing_found_or_error_falls_back_to_recognition(settings, found, expected_note):
    finder = Finder(found)
    db, worker = make_worker(settings, finder, [])
    song, folder = add_song(db, settings, lyrics_lookup=1)
    song, job = run(db, worker, song["id"])
    assert song["status"] == "done"
    assert json.loads((folder / "lyrics.json").read_text(encoding="utf-8"))["source"] == "whisper+llm"
    assert expected_note in job["steps"][3]["detail"]


def test_lookup_is_skipped_when_switched_off_or_own_lyrics_given(settings):
    finder = Finder(FoundLyrics(text="Dies ist nur ein Test"))
    db, worker = make_worker(settings, finder, [])
    off, _ = add_song(db, settings, lyrics_lookup=0)
    run(db, worker, off["id"])
    own, folder = add_song(db, settings, lyrics_lookup=1, user_lyrics="Dies ist nur\nein Test")
    run(db, worker, own["id"])
    assert finder.calls == []                                # in beiden Faellen keine Anfrage
    assert json.loads((folder / "lyrics.json").read_text(encoding="utf-8"))["source"] == "user_lyrics"


def test_youtube_title_is_used_for_the_search(settings):
    finder = Finder(None)
    db, worker = make_worker(settings, finder, [])
    song = db.create_song(title="YouTube-Video", source_url="https://youtu.be/x", lyrics_lookup=1)
    (settings.songs_dir / song["id"]).mkdir(parents=True)
    run(db, worker, song["id"])
    assert finder.calls == [("Testvideo (Attrappe)", "Niemand", 12)]


# --------------------------------------------------------------------- API

def test_api_carries_the_lookup_choice(settings):
    finder = Finder(None)
    deps = PipelineDeps(separator=FakeSeparator, transcriber=FakeTranscriber, llm=FakeLLM,
                        downloader=FakeDownloader, lyrics_finder=lambda: finder)
    app = create_app(settings, deps=deps, start_worker=False)
    with TestClient(app) as client:
        assert client.get("/api/status").json()["lyrics_lookup"] is True
        wav = ("a.wav", make_wav_bytes(seconds=6), "audio/wav")
        on = client.post("/api/songs", files={"file": wav}).json()
        off = client.post("/api/songs", files={"file": wav}, data={"lookup": "0"}).json()
        url_off = client.post("/api/songs/url", json={"url": "https://youtu.be/abc", "lookup": False}).json()
        assert (on["lyrics_lookup"], off["lyrics_lookup"], url_off["lyrics_lookup"]) == (True, False, False)
        while (job := app.state.db.claim_next_job()) is not None:
            app.state.worker.process(job)
        assert len(finder.calls) == 1

        # nachtraeglich einschalten und wieder ausschalten
        base = f"/api/songs/{off['id']}"
        assert client.post(f"{base}/reprocess", json={"mode": "lyrics", "lookup": True}).status_code == 202
        app.state.worker.process(app.state.db.claim_next_job())
        assert client.get(base).json()["lyrics_lookup"] is True and len(finder.calls) == 2
        cache = settings.songs_dir / off["id"] / "found_lyrics.json"
        cache.write_text("{}", encoding="utf-8")
        assert client.post(f"{base}/reprocess", json={"mode": "lyrics", "lookup": False}).status_code == 202
        assert not cache.exists() and client.get(base).json()["lyrics_lookup"] is False


def test_lookup_disabled_in_settings_hides_the_feature(settings):
    deps = PipelineDeps(separator=FakeSeparator, transcriber=FakeTranscriber, llm=FakeLLM)
    with TestClient(create_app(settings, deps=deps, start_worker=False)) as client:
        assert client.get("/api/status").json()["lyrics_lookup"] is False
