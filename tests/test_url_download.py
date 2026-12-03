"""Songs aus einem YouTube-Link: Pruefung des Links, API, Job-Ablauf und die
Huelle um yt-dlp (mit nachgebautem yt_dlp-Modul, ohne Netzwerk)."""

from __future__ import annotations

import sqlite3
import sys
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from karaoke.api import create_app
from karaoke.db import Database
from karaoke.pipeline.download import DownloadError, YtDlpDownloader, validate_youtube_url
from karaoke.pipeline.fake import FakeDownloader, FakeLLM, FakeSeparator, FakeTranscriber, fake_deps
from karaoke.pipeline.interfaces import PipelineDeps

GOOD_URL = "https://www.youtube.com/watch?v=aqz-KE-bpKQ"


# ------------------------------------------------------------ Link pruefen

@pytest.mark.parametrize("url", [
    GOOD_URL,
    "https://youtu.be/aqz-KE-bpKQ",
    "https://music.youtube.com/watch?v=aqz-KE-bpKQ&feature=share",
    "http://m.youtube.com/watch?v=aqz-KE-bpKQ",
    "  https://www.youtube.com/shorts/abc123  ",
])
def test_youtube_links_are_accepted(url):
    assert validate_youtube_url(url) == url.strip()


@pytest.mark.parametrize("url", [
    "",
    "youtube.com/watch?v=abc",                      # ohne https://
    "https://vimeo.com/123",
    "https://youtube.com.evil.example/watch?v=abc",  # fremde Domain, die nur so aussieht
    "https://evil.example/?u=https://www.youtube.com/watch?v=abc",
    "https://user:pass@www.youtube.com/watch?v=abc",
    "https://www.youtube.com:8443/watch?v=abc",
    "https://www.youtube.com/",                      # kein bestimmtes Video
    "file:///etc/passwd",
    "javascript:alert(1)",
    "https://www.youtube.com/watch?v=abc def",       # Leerzeichen
    "https://www.youtube.com/watch?v=" + "x" * 600,
])
def test_other_links_are_rejected(url):
    with pytest.raises(ValueError):
        validate_youtube_url(url)


# --------------------------------------------------------------------- API

@pytest.fixture
def app(settings):
    return create_app(settings, deps=fake_deps(), start_worker=False)


@pytest.fixture
def client(app):
    with TestClient(app) as test_client:
        yield test_client


def process_all(app) -> None:
    while (job := app.state.db.claim_next_job()) is not None:
        app.state.worker.process(job)


def test_link_is_downloaded_and_processed(app, client, settings):
    assert client.get("/api/status").json()["url_download"] is True
    response = client.post("/api/songs/url", json={"url": GOOD_URL, "language": "en"})
    assert response.status_code == 201
    song = response.json()
    assert song["title"] == "YouTube-Video" and song["source_url"] == GOOD_URL
    assert song["status"] == "queued" and song["language_requested"] == "en"
    assert [s["key"] for s in song["job"]["steps"]] == [
        "download", "convert", "separate", "transcribe", "lyrics", "save",
    ]

    process_all(app)

    song = client.get(f"/api/songs/{song['id']}").json()
    assert song["status"] == "done" and song["has_audio"] and song["has_lyrics"]
    # Titel und Interpret kommen aus dem Video, weil nichts angegeben war
    assert song["title"] == "Testvideo (Attrappe)" and song["artist"] == "Niemand"
    assert all(s["status"] == "done" for s in song["job"]["steps"])
    assert song["job"]["steps"][0]["detail"] == "Testvideo (Attrappe)"
    assert (settings.songs_dir / song["id"] / "source.wav").is_file()
    assert client.get(f"/media/{song['id']}/instrumental.m4a").status_code == 200


def test_title_and_artist_given_by_the_user_win(app, client):
    song = client.post("/api/songs/url", json={
        "url": GOOD_URL, "title": "Mein Titel", "artist": "Ich", "lyrics": "Dies ist nur\nein Test",
    }).json()
    process_all(app)
    song = client.get(f"/api/songs/{song['id']}").json()
    assert (song["title"], song["artist"]) == ("Mein Titel", "Ich")
    assert client.get(f"/api/songs/{song['id']}/lyrics").json()["source"] == "user_lyrics"


def test_invalid_links_are_refused_before_anything_is_stored(client):
    for url in ("https://vimeo.com/1", "kein link", "file:///etc/passwd"):
        response = client.post("/api/songs/url", json={"url": url})
        assert response.status_code == 422, url
    assert client.post("/api/songs/url", json={"url": GOOD_URL, "language": "xx!"}).status_code == 422
    assert client.post("/api/songs/url", json={}).status_code == 422
    assert client.get("/api/songs").json() == []


def test_without_downloader_the_route_says_so(settings):
    deps = PipelineDeps(separator=FakeSeparator, transcriber=FakeTranscriber, llm=FakeLLM)
    with TestClient(create_app(settings, deps=deps, start_worker=False)) as client:
        assert client.get("/api/status").json()["url_download"] is False
        assert client.post("/api/songs/url", json={"url": GOOD_URL}).status_code == 501


def test_failed_download_can_be_retried(settings):
    class Flaky(FakeDownloader):
        fail = True

        def download(self, url, target_dir, progress):
            if Flaky.fail:
                raise DownloadError("Download fehlgeschlagen: Video nicht verfügbar")
            return super().download(url, target_dir, progress)

    deps = PipelineDeps(separator=FakeSeparator, transcriber=FakeTranscriber, llm=FakeLLM, downloader=Flaky)
    app = create_app(settings, deps=deps, start_worker=False)
    with TestClient(app) as client:
        song = client.post("/api/songs/url", json={"url": GOOD_URL}).json()
        process_all(app)
        failed = client.get(f"/api/songs/{song['id']}").json()
        assert failed["status"] == "error" and "nicht verfügbar" in failed["job"]["error"]
        assert [s["status"] for s in failed["job"]["steps"]] == ["error"] + ["pending"] * 5

        Flaky.fail = False
        assert client.post(f"/api/songs/{song['id']}/reprocess", json={"mode": "lyrics"}).status_code == 202
        process_all(app)
        done = client.get(f"/api/songs/{song['id']}").json()
        assert done["status"] == "done" and done["title"] == "Testvideo (Attrappe)"

        # "Alles neu" laedt nicht noch einmal herunter, die Datei ist ja da
        assert client.post(f"/api/songs/{song['id']}/reprocess", json={"mode": "full"}).status_code == 202
        process_all(app)
        steps = client.get(f"/api/songs/{song['id']}").json()["job"]["steps"]
        assert [s["status"] for s in steps] == ["skipped"] + ["done"] * 5


def test_file_uploads_keep_their_five_steps(app, client):
    from .conftest import make_wav_bytes

    song = client.post("/api/songs", files={"file": ("a.wav", make_wav_bytes(seconds=6), "audio/wav")}).json()
    assert [s["key"] for s in song["job"]["steps"]] == ["convert", "separate", "transcribe", "lyrics", "save"]
    assert song["source_url"] is None


# -------------------------------------------------------- Datenbank-Umbau

def test_existing_database_gets_the_new_column(tmp_path):
    path = tmp_path / "alt.sqlite3"
    old_schema = Path(__file__).parent.parent.joinpath("karaoke", "db.py").read_text(encoding="utf-8")
    assert "source_url         TEXT" in old_schema
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE songs (
            id TEXT PRIMARY KEY, title TEXT NOT NULL, artist TEXT NOT NULL DEFAULT '',
            original_filename TEXT NOT NULL DEFAULT '', source_file TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'queued', language_requested TEXT, language TEXT,
            user_lyrics TEXT, duration REAL, lyrics_offset REAL NOT NULL DEFAULT 0,
            vocals_volume REAL NOT NULL DEFAULT 0, is_demo INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL, updated_at REAL NOT NULL);
        INSERT INTO songs (id, title, status, created_at, updated_at) VALUES ('alt1', 'Alter Song', 'done', 1, 1);
    """)
    con.commit()
    con.close()

    db = Database(path)
    song = db.get_song("alt1")
    assert song["title"] == "Alter Song" and song["source_url"] is None
    db.update_song("alt1", source_url=GOOD_URL)
    assert Database(path).get_song("alt1")["source_url"] == GOOD_URL  # zweites Oeffnen aendert nichts


# -------------------------------------------- Huelle um yt-dlp (ohne Netz)

@pytest.fixture
def fake_yt_dlp(monkeypatch):
    state: dict = {"info": {"title": "Videotitel", "uploader": "Kanal", "duration": 200, "ext": "m4a"}}

    class YoutubeDL:
        def __init__(self, options):
            state["options"] = options

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download):
            state["extract"] = (url, download)
            if "error" in state:
                raise RuntimeError(state["error"])
            return dict(state["info"])

        def process_ie_result(self, info, download):
            assert download is True
            target = Path(state["options"]["outtmpl"].replace("%(ext)s", info["ext"]))
            target.write_bytes(b"audio")
            for hook in state["options"]["progress_hooks"]:
                hook({"status": "downloading", "downloaded_bytes": 50, "total_bytes": 100})
                hook({"status": "finished"})
            return info

        def prepare_filename(self, info):
            return state["options"]["outtmpl"].replace("%(ext)s", info["ext"])

    module = types.ModuleType("yt_dlp")
    module.YoutubeDL = YoutubeDL
    monkeypatch.setitem(sys.modules, "yt_dlp", module)
    return state


def test_wrapper_downloads_only_the_audio_of_one_video(tmp_path, fake_yt_dlp):
    fractions: list[float] = []
    info = YtDlpDownloader(tmp_path / "cache", max_minutes=20, max_megabytes=10).download(
        GOOD_URL, tmp_path / "song", fractions.append
    )
    options = fake_yt_dlp["options"]
    assert info.path == tmp_path / "song" / "source.m4a" and info.path.read_bytes() == b"audio"
    assert (info.title, info.artist, info.duration) == ("Videotitel", "Kanal", 200.0)
    assert fractions == [0.5]
    assert fake_yt_dlp["extract"] == (GOOD_URL, False)
    assert options["format"].startswith("bestaudio") and options["noplaylist"] is True
    assert options["max_filesize"] == 10 * 1024 * 1024
    assert Path(options["cachedir"]) == tmp_path / "cache"  # Cache bleibt im Projektordner
    assert set(options["js_runtimes"]) == {"deno"}


def test_wrapper_prefers_track_and_artist_tags(tmp_path, fake_yt_dlp):
    fake_yt_dlp["info"].update(track="Songname", artist="Band")
    info = YtDlpDownloader(tmp_path / "c").download(GOOD_URL, tmp_path / "s", lambda f: None)
    assert (info.title, info.artist) == ("Songname", "Band")


@pytest.mark.parametrize("change, expected", [
    ({"duration": 3 * 3600}, "höchstens 20 Minuten"),
    ({"is_live": True}, "Livestream"),
    ({"_type": "playlist", "entries": []}, "Playlist"),
])
def test_wrapper_refuses_long_live_and_playlist(tmp_path, fake_yt_dlp, change, expected):
    fake_yt_dlp["info"].update(change)
    with pytest.raises(DownloadError, match=expected):
        YtDlpDownloader(tmp_path / "c", max_minutes=20).download(GOOD_URL, tmp_path / "s", lambda f: None)
    assert not list((tmp_path / "s").glob("source.*"))


def test_wrapper_turns_library_errors_into_readable_messages(tmp_path, fake_yt_dlp):
    fake_yt_dlp["error"] = "\x1b[0;31mERROR:\x1b[0m [youtube] abc: Video unavailable"
    with pytest.raises(DownloadError, match=r"^Download fehlgeschlagen: \[youtube\] abc: Video unavailable$"):
        YtDlpDownloader(tmp_path / "c").download(GOOD_URL, tmp_path / "s", lambda f: None)
