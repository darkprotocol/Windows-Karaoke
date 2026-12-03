"""Job-Ablauf und Pipeline mit Attrappen fuer die Modell-Schritte.
ffmpeg laeuft dabei echt (aus dem Paket imageio-ffmpeg)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from karaoke.db import Database
from karaoke.jobs import JobWorker
from karaoke.lyrics import Word
from karaoke.pipeline.fake import FakeLLM, FakeSeparator, FakeTranscriber, fake_deps
from karaoke.pipeline.interfaces import PipelineDeps, Transcript
from karaoke.pipeline.runner import STEP_DEFS

from .conftest import make_wav_bytes


class Recorder:
    """Protokolliert, welches 'Modell' wann geladen und entladen wurde."""

    def __init__(self):
        self.events: list[str] = []
        self.loaded: set[str] = set()
        self.max_loaded = 0

    def load(self, name: str) -> None:
        self.loaded.add(name)
        self.max_loaded = max(self.max_loaded, len(self.loaded))
        self.events.append(f"load {name}")

    def unload(self, name: str) -> None:
        self.loaded.discard(name)
        self.events.append(f"unload {name}")


def recording_deps(recorder: Recorder, llm_reply=None, transcript_words=None) -> PipelineDeps:
    class Sep(FakeSeparator):
        def separate(self, *args, **kwargs):
            recorder.load("demucs")
            try:
                return super().separate(*args, **kwargs)
            finally:
                recorder.unload("demucs")

    class Trans(FakeTranscriber):
        def transcribe(self, wav, language):
            recorder.load("whisper")
            try:
                if transcript_words is not None:
                    return Transcript(language=language or "en", words=transcript_words)
                return super().transcribe(wav, language)
            finally:
                recorder.unload("whisper")

    class LLM(FakeLLM):
        def __enter__(self):
            recorder.load("llm")
            return self

        def __exit__(self, *exc):
            recorder.unload("llm")

        def complete(self, messages, max_tokens):
            if llm_reply is not None:
                return llm_reply
            return super().complete(messages, max_tokens)

    return PipelineDeps(separator=Sep, transcriber=Trans, llm=LLM)


@pytest.fixture
def db(settings) -> Database:
    return Database(settings.db_path)


def add_song(db: Database, settings, **fields) -> dict:
    song = db.create_song(title="Test", original_filename="test.wav", source_file="source.wav", **fields)
    directory = settings.songs_dir / song["id"]
    directory.mkdir(parents=True)
    (directory / "source.wav").write_bytes(make_wav_bytes(seconds=12))
    return song


def run_next(worker: JobWorker) -> None:
    job = worker.db.claim_next_job()
    assert job is not None
    worker.process(job)


def lyrics_of(settings, song_id: str) -> dict:
    return json.loads((settings.songs_dir / song_id / "lyrics.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- Pipeline

def test_full_run_produces_files_steps_and_timings(db, settings):
    recorder = Recorder()
    worker = JobWorker(db, settings, recording_deps(recorder))
    song = add_song(db, settings)
    worker.enqueue(song["id"])
    run_next(worker)

    song = db.get_song(song["id"])
    job = db.latest_job(song["id"])
    directory = settings.songs_dir / song["id"]
    assert song["status"] == "done" and job["status"] == "done" and job["error"] is None
    assert song["duration"] == pytest.approx(12.0, abs=0.05)
    assert song["language"] == "de"
    for name in ("instrumental.m4a", "vocals.m4a", "transcript.json", "lyrics.json", "source.wav"):
        assert (directory / name).stat().st_size > 0, name
    assert not (directory / "work").exists()  # Zwischendateien sind weg

    assert [s["key"] for s in job["steps"]] == [key for key, _ in STEP_DEFS]
    assert all(s["status"] == "done" for s in job["steps"])
    assert all(isinstance(s["seconds"], float) for s in job["steps"])
    assert "fake" in job["steps"][1]["detail"]

    doc = lyrics_of(settings, song["id"])
    assert doc["source"] == "whisper+llm" and doc["llm"]["chunks_failed"] == 0
    transcript = json.loads((directory / "transcript.json").read_text(encoding="utf-8"))
    flat = [w for line in doc["lines"] for w in line["words"]]
    assert [(w["start"], w["end"]) for w in flat] == [(w["start"], w["end"]) for w in transcript["words"]]
    assert all(len(line["words"]) <= 4 for line in doc["lines"])


def test_models_run_one_after_another_never_together(db, settings):
    recorder = Recorder()
    worker = JobWorker(db, settings, recording_deps(recorder))
    worker.enqueue(add_song(db, settings)["id"])
    run_next(worker)
    assert recorder.events == [
        "load demucs", "unload demucs", "load whisper", "unload whisper", "load llm", "unload llm",
    ]
    assert recorder.max_loaded == 1
    assert recorder.loaded == set()


def test_user_lyrics_are_aligned_and_llm_is_not_loaded(db, settings):
    recorder = Recorder()
    heard = [Word("hello", 1.0, 1.4), Word("wurld", 1.5, 1.9), Word("again", 3.0, 3.5)]
    worker = JobWorker(db, settings, recording_deps(recorder, transcript_words=heard))
    song = add_song(db, settings, user_lyrics="[Verse]\nHello world\nagain!")
    worker.enqueue(song["id"])
    run_next(worker)

    doc = lyrics_of(settings, song["id"])
    assert doc["source"] == "user_lyrics"
    assert [[w["text"] for w in line["words"]] for line in doc["lines"]] == [["Hello", "world"], ["again!"]]
    assert [(w["start"], w["end"]) for line in doc["lines"] for w in line["words"]] == [
        (1.0, 1.4), (1.5, 1.9), (3.0, 3.5),
    ]
    assert doc["alignment"] == {"matched": 2, "total": 3}
    assert "load llm" not in recorder.events


def test_invalid_llm_answer_keeps_uncorrected_text(db, settings):
    recorder = Recorder()
    worker = JobWorker(db, settings, recording_deps(recorder, llm_reply="Das ist kein JSON"))
    song = add_song(db, settings)
    worker.enqueue(song["id"])
    run_next(worker)

    assert db.get_song(song["id"])["status"] == "done"
    doc = lyrics_of(settings, song["id"])
    assert doc["source"] == "whisper+llm"
    assert doc["llm"]["chunks_failed"] == doc["llm"]["chunks"] >= 1
    assert doc["llm"]["corrections"] == 0
    assert "unkorrigiert" in db.latest_job(song["id"])["steps"][3]["detail"]
    assert "unload llm" in recorder.events  # auch im Fehlerfall entladen


def test_llm_that_fails_to_load_degrades_to_whisper_text(db, settings):
    class Broken:
        def __enter__(self):
            raise RuntimeError("Modell passt nicht in den Speicher")

        def __exit__(self, *exc):
            return None

    deps = PipelineDeps(separator=FakeSeparator, transcriber=FakeTranscriber, llm=Broken)
    worker = JobWorker(db, settings, deps)
    song = add_song(db, settings)
    worker.enqueue(song["id"])
    run_next(worker)

    assert db.get_song(song["id"])["status"] == "done"
    doc = lyrics_of(settings, song["id"])
    assert doc["source"] == "whisper" and "Speicher" in doc["llm_error"]
    assert len(doc["lines"]) > 0


def test_llm_disabled(db, settings):
    deps = PipelineDeps(separator=FakeSeparator, transcriber=FakeTranscriber, llm=None)
    worker = JobWorker(db, settings, deps)
    song = add_song(db, settings)
    worker.enqueue(song["id"])
    run_next(worker)
    assert lyrics_of(settings, song["id"])["source"] == "whisper"


def test_no_vocals_gives_empty_lyrics(db, settings):
    worker = JobWorker(db, settings, recording_deps(Recorder(), transcript_words=[]))
    song = add_song(db, settings)
    worker.enqueue(song["id"])
    run_next(worker)
    assert db.get_song(song["id"])["status"] == "done"
    assert lyrics_of(settings, song["id"])["lines"] == []


def test_rerun_skips_steps_whose_results_exist(db, settings):
    recorder = Recorder()
    worker = JobWorker(db, settings, recording_deps(recorder))
    song = add_song(db, settings)
    worker.enqueue(song["id"])
    run_next(worker)
    recorder.events.clear()

    # nur neuen Text ausrichten: weder Demucs noch Whisper noch das LLM laufen
    db.update_song(song["id"], user_lyrics="Dies ist nur ein Test")
    worker.enqueue(song["id"])
    run_next(worker)
    job = db.latest_job(song["id"])
    assert [s["status"] for s in job["steps"]] == ["skipped", "skipped", "skipped", "done", "done"]
    assert recorder.events == []
    assert lyrics_of(settings, song["id"])["source"] == "user_lyrics"
    assert db.get_song(song["id"])["duration"] == pytest.approx(12.0, abs=0.05)

    # andere Sprache gewuenscht: Whisper laeuft erneut, Demucs nicht
    db.update_song(song["id"], language_requested="en", user_lyrics=None)
    worker.enqueue(song["id"])
    run_next(worker)
    assert recorder.events == ["load whisper", "unload whisper", "load llm", "unload llm"]
    assert db.get_song(song["id"])["language"] == "en"


def test_failure_marks_step_job_and_song(db, settings):
    class Exploding:
        def transcribe(self, wav, language):
            raise RuntimeError("faster-whisper ist nicht installiert.")

    deps = PipelineDeps(separator=FakeSeparator, transcriber=Exploding, llm=None)
    worker = JobWorker(db, settings, deps)
    song = add_song(db, settings)
    worker.enqueue(song["id"])
    run_next(worker)

    job = db.latest_job(song["id"])
    assert db.get_song(song["id"])["status"] == "error"
    assert job["status"] == "error" and "faster-whisper" in job["error"]
    assert [s["status"] for s in job["steps"]] == ["done", "done", "error", "pending", "pending"]
    assert not (settings.songs_dir / song["id"] / "work").exists()
    # die Stimmtrennung bleibt erhalten und wird beim naechsten Versuch nicht wiederholt
    assert (settings.songs_dir / song["id"] / "instrumental.m4a").is_file()


def test_broken_audio_file_fails_in_convert_step(db, settings):
    worker = JobWorker(db, settings, fake_deps())
    song = add_song(db, settings)
    (settings.songs_dir / song["id"] / "source.wav").write_bytes(b"das ist keine Audiodatei")
    worker.enqueue(song["id"])
    run_next(worker)
    job = db.latest_job(song["id"])
    assert job["status"] == "error" and "ffmpeg" in job["error"]
    assert job["steps"][0]["status"] == "error"


# -------------------------------------------------------------- Warteschlange

def test_worker_thread_processes_songs_strictly_one_at_a_time(db, settings):
    active = 0
    peak = 0
    order: list[str] = []
    lock = threading.Lock()

    class SlowSeparator(FakeSeparator):
        def separate(self, wav_path, *args, **kwargs):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
                order.append(Path(wav_path).parent.parent.name)
            time.sleep(0.3)
            try:
                return super().separate(wav_path, *args, **kwargs)
            finally:
                with lock:
                    active -= 1

    deps = PipelineDeps(separator=SlowSeparator, transcriber=FakeTranscriber, llm=FakeLLM)
    worker = JobWorker(db, settings, deps)
    ids = [add_song(db, settings)["id"] for _ in range(3)]
    for song_id in ids:
        worker.enqueue(song_id)
    assert db.queue_positions() == {ids[0]: 1, ids[1]: 2, ids[2]: 3}

    worker.start()
    try:
        deadline = time.time() + 60
        while time.time() < deadline and any(db.get_song(i)["status"] != "done" for i in ids):
            time.sleep(0.05)
    finally:
        worker.stop()
    assert [db.get_song(i)["status"] for i in ids] == ["done"] * 3
    assert peak == 1
    assert order == ids  # in Reihenfolge des Hochladens
    assert db.queue_positions() == {}


def test_interrupted_job_is_requeued_on_restart(db, settings):
    song = add_song(db, settings)
    worker = JobWorker(db, settings, fake_deps())
    worker.enqueue(song["id"])
    job = db.claim_next_job()  # Job "laeuft", dann stuerzt der Prozess ab
    steps = job["steps"]
    steps[0]["status"] = "done"
    steps[1]["status"] = "running"
    db.update_job(job["id"], steps=steps, current_step="separate")
    db.update_song(song["id"], status="processing")

    restarted = Database(settings.db_path)
    assert restarted.requeue_interrupted() == 1
    assert restarted.get_song(song["id"])["status"] == "queued"
    requeued = restarted.latest_job(song["id"])
    assert requeued["status"] == "queued"
    assert [s["status"] for s in requeued["steps"]][:2] == ["done", "pending"]
    assert restarted.requeue_interrupted() == 0

    worker = JobWorker(restarted, settings, fake_deps())
    run_next(worker)
    assert restarted.get_song(song["id"])["status"] == "done"


def test_deleted_song_job_ends_cleanly(db, settings):
    worker = JobWorker(db, settings, fake_deps())
    song = add_song(db, settings)
    job = worker.enqueue(song["id"])
    claimed = db.claim_next_job()
    db.delete_song(song["id"])  # loescht per ON DELETE CASCADE auch den Job
    worker.process(claimed)
    assert db.get_job(job["id"]) is None
    assert db.claim_next_job() is None
