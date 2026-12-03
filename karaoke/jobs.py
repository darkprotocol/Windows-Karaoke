"""Hintergrund-Verarbeitung: ein einziger Worker-Thread, also immer nur ein Song
gleichzeitig. Die Warteschlange liegt in SQLite und uebersteht einen Neustart."""

from __future__ import annotations

import logging
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .config import Settings
from .db import Database
from .pipeline.interfaces import PipelineDeps
from .pipeline.runner import LYRICS_FILE, new_steps, run_pipeline

log = logging.getLogger(__name__)

# Windows: Kennzahlen fuer SetThreadExecutionState
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


@contextmanager
def keep_awake() -> Iterator[None]:
    """Verhindert unter Windows den Ruhezustand, solange ein Song verarbeitet wird.

    SetThreadExecutionState gilt fuer den aufrufenden Thread; die Verarbeitung laeuft
    komplett im Worker-Thread. Der Bildschirm darf weiterhin ausgehen. Auf anderen
    Systemen passiert nichts.
    """
    kernel = None
    if sys.platform == "win32":
        try:
            import ctypes

            kernel = ctypes.windll.kernel32
            kernel.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        except Exception:
            log.warning("Der Ruhezustand ließ sich nicht sperren.", exc_info=True)
            kernel = None
    try:
        yield
    finally:
        if kernel is not None:
            kernel.SetThreadExecutionState(ES_CONTINUOUS)


def real_deps(settings: Settings) -> PipelineDeps:
    """Die echten Modell-Schritte. Importiert die schweren Pakete erst bei Benutzung."""
    from .pipeline.separate import DemucsSeparator
    from .pipeline.transcribe import FasterWhisperTranscriber

    def whisper_ref() -> str:
        local = settings.model_dir(settings.whisper_model)
        return str(local) if (local / "model.bin").is_file() else settings.whisper_model

    return PipelineDeps(
        separator=lambda: DemucsSeparator(settings.demucs_model, settings.demucs_device),
        transcriber=lambda: FasterWhisperTranscriber(
            whisper_ref(), settings.whisper_device, settings.whisper_compute
        ),
        llm=_llm_factory(settings),
        downloader=_downloader_factory(settings),
        lyrics_finder=_lyrics_finder_factory(settings),
    )


def _llm_factory(settings: Settings):
    """Qwen ueber llama.cpp: erst die Vulkan-Fassung (Grafikkarte), dann die CPU-Fassung."""
    if not settings.llm_enabled:
        return None
    from .pipeline.llm import LlamaServerLLM
    from .tools import list_devices, llama_server, pick_device

    def create():
        servers: list[tuple[str, list[str]]] = []
        device = None
        vulkan = llama_server("vulkan")
        if vulkan is not None and settings.llm_gpu != "off":
            # gezielt die dedizierte Grafikkarte nehmen, nicht die Grafik im Prozessor
            device = pick_device(list_devices(vulkan), settings.llm_gpu)
            if device is not None:
                servers.append(("vulkan", [str(vulkan), "--device", device["id"]]))
        cpu = llama_server("cpu")
        if cpu is not None:
            servers.append(("cpu", [str(cpu)]))
        llm = LlamaServerLLM(
            settings.llm_path, servers, settings.llm_context,
            log_file=settings.data_dir / "logs" / "llama-server.log",
        )
        if device is not None:
            llm.device_name = f"{device['name']}, {device['total_mib'] / 1024:.0f} GB"
        return llm

    return create


def _downloader_factory(settings: Settings):
    """Download per YouTube-Link, sofern yt-dlp installiert ist."""
    try:
        import yt_dlp  # noqa: F401
    except ImportError:
        return None
    from .config import ROOT
    from .pipeline.download import YtDlpDownloader

    return lambda: YtDlpDownloader(
        cache_dir=ROOT / ".tools" / "cache" / "yt-dlp",
        max_minutes=settings.max_download_minutes,
        max_megabytes=settings.max_upload_mb,
    )


def _lyrics_finder_factory(settings: Settings):
    """Songtext-Suche bei LRCLIB, sofern nicht in .env abgeschaltet."""
    if not settings.lyrics_lookup:
        return None
    from .pipeline.lyrics_lookup import LrclibFinder

    return LrclibFinder


def _downloader_factory(settings: Settings):
    """Download per YouTube-Link, sofern yt-dlp installiert ist."""
    try:
        import yt_dlp  # noqa: F401
    except ImportError:
        return None
    from .config import ROOT
    from .pipeline.download import YtDlpDownloader

    return lambda: YtDlpDownloader(
        cache_dir=ROOT / ".tools" / "cache" / "yt-dlp",
        max_minutes=settings.max_download_minutes,
        max_megabytes=settings.max_upload_mb,
    )


class DbReporter:
    """Schreibt Status, Fortschritt und Dauer jedes Schritts in die Job-Zeile."""

    WRITE_INTERVAL = 0.4

    def __init__(self, db: Database, job: dict[str, Any]):
        self.db = db
        self.job_id = job["id"]
        self.steps = job["steps"] or new_steps()
        self._started: dict[str, float] = {}
        self._last_write = 0.0

    def _step(self, key: str) -> dict[str, Any]:
        return next(step for step in self.steps if step["key"] == key)

    def _write(self, current: str | None) -> None:
        self.db.update_job(self.job_id, steps=self.steps, current_step=current)
        self._last_write = time.monotonic()

    def start(self, key: str) -> None:
        self._started[key] = time.perf_counter()
        self._step(key).update(status="running", progress=None, detail="")
        self._write(key)

    def progress(self, key: str, fraction: float) -> None:
        self._step(key)["progress"] = round(max(0.0, min(1.0, fraction)), 3)
        if time.monotonic() - self._last_write >= self.WRITE_INTERVAL:
            self._write(key)

    def finish(self, key: str, detail: str = "", skipped: bool = False) -> None:
        step = self._step(key)
        started = self._started.pop(key, None)
        step.update(
            status="skipped" if skipped else "done",
            progress=1.0,
            detail=detail,
            seconds=None if started is None else round(time.perf_counter() - started, 2),
        )
        self._write(key)

    def fail(self, message: str) -> None:
        for step in self.steps:
            if step["status"] == "running":
                started = self._started.pop(step["key"], None)
                step.update(
                    status="error",
                    detail=message,
                    seconds=None if started is None else round(time.perf_counter() - started, 2),
                )
        self._write(None)


class JobWorker:
    def __init__(self, db: Database, settings: Settings, deps: PipelineDeps):
        self.db = db
        self.settings = settings
        self.deps = deps
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.current_song_id: str | None = None

    # -------------------------------------------------------------- Steuerung

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._loop, name="karaoke-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None

    def enqueue(self, song_id: str) -> dict[str, Any]:
        song = self.db.get_song(song_id)
        with_download = bool(song and song.get("source_url"))
        job = self.db.create_job(song_id, new_steps(with_download))
        self.db.update_song(song_id, status="queued")
        self._wake.set()
        return job

    def song_dir(self, song_id: str) -> Path:
        return self.settings.songs_dir / song_id

    # ------------------------------------------------------------------ Lauf

    def _loop(self) -> None:
        while not self._stop.is_set():
            job = None
            try:
                job = self.db.claim_next_job()
            except Exception:
                log.exception("Warteschlange konnte nicht gelesen werden.")
            if job is None:
                self._wake.wait(1.0)
                self._wake.clear()
                continue
            self.process(job)

    def _apply_metadata(self, song: dict[str, Any], meta: dict[str, str]) -> None:
        """Uebernimmt Titel und Interpret aus dem Download, wo der Nutzer nichts angegeben hat."""
        from .pipeline.download import URL_PLACEHOLDER_TITLE

        fields: dict[str, Any] = {}
        if meta.get("title") and song["title"] == URL_PLACEHOLDER_TITLE:
            fields["title"] = meta["title"][:200]
        if meta.get("artist") and not song["artist"]:
            fields["artist"] = meta["artist"][:200]
        if fields:
            self.db.update_song(song["id"], **fields)

    def process(self, job: dict[str, Any]) -> None:
        """Verarbeitet genau einen Job (synchron; in Tests auch direkt aufrufbar)."""
        song = self.db.get_song(job["song_id"])
        if song is None:
            self.db.update_job(job["id"], status="error", error="Song wurde gelöscht.", finished_at=time.time())
            return
        reporter = DbReporter(self.db, job)
        self.current_song_id = song["id"]
        self.db.update_song(song["id"], status="processing")
        log.info("Starte Verarbeitung von %s (%s)", song["id"], song["title"])
        started = time.perf_counter()
        try:
            with keep_awake():
                result = run_pipeline(
                    song, self.song_dir(song["id"]), self.deps, reporter, self.settings.llm_enabled,
                    on_metadata=lambda meta: self._apply_metadata(song, meta),
                )
            self.db.update_song(
                song["id"], status="done", language=result.language, duration=result.duration
            )
            self.db.update_job(job["id"], status="done", current_step=None, finished_at=time.time())
            log.info("Fertig: %s in %.1f s", song["id"], time.perf_counter() - started)
        except Exception as exc:
            log.exception("Verarbeitung von %s fehlgeschlagen", song["id"])
            message = f"{type(exc).__name__}: {exc}"[:500]
            reporter.fail(message)
            self.db.update_job(job["id"], status="error", error=message, finished_at=time.time())
            if self.db.get_song(song["id"]) is not None:
                # Gab es schon ein frueheres Ergebnis, bleibt der Song spielbar.
                has_result = (self.song_dir(song["id"]) / LYRICS_FILE).is_file()
                self.db.update_song(song["id"], status="done" if has_result else "error")
        finally:
            self.current_song_id = None
