"""REST-API mit Attrappen fuer die Modelle. Der Worker wird in den meisten Tests
von Hand angestossen, damit der Ablauf deterministisch ist."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from karaoke.api import create_app
from karaoke.config import load_settings
from karaoke.pipeline.fake import fake_deps

from .conftest import make_wav_bytes


@pytest.fixture
def app(settings):
    return create_app(settings, deps=fake_deps(), start_worker=False)


@pytest.fixture
def client(app):
    with TestClient(app) as test_client:
        yield test_client


def upload(client, name="Mein Song.wav", **fields):
    return client.post(
        "/api/songs",
        files={"file": (name, make_wav_bytes(seconds=6), "audio/wav")},
        data=fields,
    )


def process_all(app) -> None:
    worker = app.state.worker
    while (job := app.state.db.claim_next_job()) is not None:
        worker.process(job)


def test_pages_and_static_files_are_served(client):
    for path in ("/", "/player", "/editor"):
        response = client.get(path)
        assert response.status_code == 200 and "<!doctype html>" in response.text.lower()
    assert client.get("/static/app.css").status_code == 200
    assert "AudioEngine" in client.get("/static/audio-engine.js").text


def test_status_reports_configuration(client):
    status = client.get("/api/status").json()
    assert status["llm_model"] == "Qwen3.5-9B-Q4_K_M.gguf" and status["platform"]
    assert status["queued"] == 0 and status["processing"] is None
    assert ".flac" in status["allowed_extensions"]


def test_upload_process_and_play(app, client):
    response = upload(client, artist="Jemand", language="de")
    assert response.status_code == 201
    song = response.json()
    assert song["title"] == "Mein Song" and song["artist"] == "Jemand"
    assert song["status"] == "queued" and song["queue_position"] == 1
    assert song["language_requested"] == "de"
    assert [s["status"] for s in song["job"]["steps"]] == ["pending"] * 5
    assert client.get(f"/api/songs/{song['id']}/lyrics").status_code == 404
    assert client.get(f"/media/{song['id']}/instrumental.m4a").status_code == 404

    process_all(app)

    song = client.get(f"/api/songs/{song['id']}").json()
    assert song["status"] == "done" and song["has_lyrics"] and song["has_audio"]
    assert song["queue_position"] is None
    assert song["duration"] == pytest.approx(6.0, abs=0.05)
    lyrics = client.get(f"/api/songs/{song['id']}/lyrics").json()
    assert lyrics["lines"] and lyrics["lines"][0]["words"][0]["text"] == "Dies"
    for name in ("instrumental.m4a", "vocals.m4a"):
        media = client.get(f"/media/{song['id']}/{name}")
        assert media.status_code == 200 and media.headers["content-type"] == "audio/mp4"
        assert len(media.content) > 1000
    # Teilabrufe (Range) braucht der Browser zum Spulen
    partial = client.get(f"/media/{song['id']}/vocals.m4a", headers={"Range": "bytes=0-99"})
    assert partial.status_code == 206 and len(partial.content) == 100
    assert client.get(f"/media/{song['id']}/source.wav").status_code == 404
    assert [s["id"] for s in client.get("/api/songs").json()] == [song["id"]]


@pytest.mark.parametrize("name", ["song.mp3", "song.flac", "song.m4a", "SONG.WAV"])
def test_all_four_formats_are_accepted(client, name):
    assert upload(client, name=name).status_code == 201


def test_upload_validation(client):
    assert upload(client, name="notizen.txt").status_code == 415
    assert upload(client, name="video.mp4").status_code == 415
    assert upload(client, language="deutsch!").status_code == 422
    empty = client.post("/api/songs", files={"file": ("leer.wav", b"", "audio/wav")})
    assert empty.status_code == 400
    assert client.get("/api/songs").json() == []


def test_upload_size_limit(tmp_path):
    settings = load_settings(
        env={"DATA_DIR": str(tmp_path / "d"), "MODELS_DIR": str(tmp_path / "m"), "DEMO_SONG": "0", "MAX_UPLOAD_MB": "1"},
        env_file=tmp_path / "x.env",
    )
    app = create_app(settings, deps=fake_deps(), start_worker=False)
    with TestClient(app) as client:
        big = client.post("/api/songs", files={"file": ("gross.wav", make_wav_bytes(seconds=8), "audio/wav")})
        assert big.status_code == 413
        assert client.get("/api/songs").json() == []
        assert list(settings.songs_dir.iterdir()) == []


def test_user_lyrics_at_upload_are_aligned(app, client):
    song = upload(client, lyrics="Dies ist nur\nein Test").json()
    assert song["has_user_lyrics"] is True
    process_all(app)
    lyrics = client.get(f"/api/songs/{song['id']}/lyrics").json()
    assert lyrics["source"] == "user_lyrics"
    assert [[w["text"] for w in line["words"]] for line in lyrics["lines"]] == [["Dies", "ist", "nur"], ["ein", "Test"]]
    assert client.get(f"/api/songs/{song['id']}").json()["user_lyrics"] == "Dies ist nur\nein Test"


def test_patch_player_settings(app, client):
    song = upload(client).json()
    patched = client.patch(f"/api/songs/{song['id']}", json={"lyrics_offset": -0.35, "vocals_volume": 0.2, "title": "Neu"})
    assert patched.status_code == 200
    assert (patched.json()["lyrics_offset"], patched.json()["vocals_volume"], patched.json()["title"]) == (-0.35, 0.2, "Neu")
    assert client.patch(f"/api/songs/{song['id']}", json={"vocals_volume": 3}).status_code == 422
    assert client.patch("/api/songs/gibtsnicht", json={"title": "x"}).status_code == 404


def test_editor_saves_validated_lyrics(app, client):
    song = upload(client).json()
    blocked = client.put(f"/api/songs/{song['id']}/lyrics", json={"lines": []})
    assert blocked.status_code == 409  # waehrend der Verarbeitung gesperrt
    process_all(app)

    edited = {"language": "de", "source": "whisper+llm", "lines": [
        {"words": [{"text": "Zweite", "start": 3.0, "end": 3.5}]},
        {"words": [{"text": "Erste", "start": 1.0, "end": 1.5}, {"text": "Zeile", "start": 1.6, "end": 2.0}]},
    ]}
    saved = client.put(f"/api/songs/{song['id']}/lyrics", json=edited)
    assert saved.status_code == 200
    stored = client.get(f"/api/songs/{song['id']}/lyrics").json()
    assert stored == saved.json()
    assert [line["start"] for line in stored["lines"]] == [1.0, 3.0]
    assert stored["edited"] is True and "llm" in stored

    bad = {"lines": [{"words": [{"text": "x", "start": 5, "end": 1}]}]}
    assert client.put(f"/api/songs/{song['id']}/lyrics", json=bad).status_code == 422
    assert client.get(f"/api/songs/{song['id']}/lyrics").json() == stored  # unveraendert


def test_reprocess_modes(app, client):
    song = upload(client).json()
    process_all(app)
    base = f"/api/songs/{song['id']}"

    # eigenen Text nachreichen: nur der Text-Schritt laeuft
    assert client.post(f"{base}/reprocess", json={"mode": "lyrics", "lyrics": "Dies ist\nnur ein Test"}).status_code == 202
    assert client.post(f"{base}/reprocess", json={"mode": "lyrics"}).status_code == 409  # laeuft schon
    process_all(app)
    job = client.get(base).json()["job"]
    assert [s["status"] for s in job["steps"]] == ["skipped", "skipped", "skipped", "done", "done"]
    assert client.get(f"{base}/lyrics").json()["source"] == "user_lyrics"

    # Sprache ueberschreiben und Text entfernen: Whisper laeuft neu
    assert client.post(f"{base}/reprocess", json={"mode": "transcribe", "language": "en", "lyrics": ""}).status_code == 202
    process_all(app)
    detail = client.get(base).json()
    assert detail["language"] == "en" and detail["language_requested"] == "en" and not detail["has_user_lyrics"]
    assert [s["status"] for s in detail["job"]["steps"]] == ["skipped", "skipped", "done", "done", "done"]

    # alles von vorn, Sprache wieder automatisch
    assert client.post(f"{base}/reprocess", json={"mode": "full", "language": "auto"}).status_code == 202
    process_all(app)
    detail = client.get(base).json()
    assert detail["language_requested"] is None
    assert [s["status"] for s in detail["job"]["steps"]] == ["done"] * 5
    assert client.post(f"{base}/reprocess", json={"mode": "quatsch"}).status_code == 422


def test_delete_removes_files_and_rows(app, client, settings):
    song = upload(client).json()
    process_all(app)
    directory = settings.songs_dir / song["id"]
    assert directory.is_dir()
    assert client.delete(f"/api/songs/{song['id']}").status_code == 204
    assert not directory.exists()
    assert client.get(f"/api/songs/{song['id']}").status_code == 404
    assert client.delete(f"/api/songs/{song['id']}").status_code == 404


def test_background_worker_runs_uploads_automatically(settings):
    app = create_app(settings, deps=fake_deps(delay=0.05))
    with TestClient(app) as client:
        ids = [upload(client, name=f"song{i}.wav").json()["id"] for i in range(2)]
        deadline = time.time() + 60
        while time.time() < deadline:
            songs = {s["id"]: s for s in client.get("/api/songs").json()}
            if all(songs[i]["status"] == "done" for i in ids):
                break
            time.sleep(0.05)
        assert all(songs[i]["status"] == "done" for i in ids)


def test_demo_song_is_seeded_once(tmp_path):
    settings = load_settings(
        env={"DATA_DIR": str(tmp_path / "d"), "MODELS_DIR": str(tmp_path / "m")}, env_file=tmp_path / "x.env"
    )
    with TestClient(create_app(settings, deps=fake_deps(), start_worker=False)) as client:
        songs = client.get("/api/songs").json()
        assert [(s["id"], s["status"], s["is_demo"], s["has_audio"], s["has_lyrics"]) for s in songs] == [
            ("demo", "done", True, True, True)
        ]
        lyrics = client.get("/api/songs/demo/lyrics").json()
        assert lyrics["lines"][0]["words"][0]["text"] == "Bruder"
        assert client.post("/api/songs/demo/reprocess", json={"mode": "full"}).status_code == 400
        assert client.delete("/api/songs/demo").status_code == 204
    # nach dem Loeschen kommt der Beispielsong nicht ungefragt zurueck
    with TestClient(create_app(settings, deps=fake_deps(), start_worker=False)) as client:
        assert client.get("/api/songs").json() == []
