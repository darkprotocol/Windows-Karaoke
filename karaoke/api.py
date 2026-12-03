"""FastAPI-Anwendung: REST-API, Mediendateien und das statische Frontend."""

from __future__ import annotations

import json
import logging
import re
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import ALLOWED_EXTENSIONS, Settings, load_settings
from .db import Database
from .demo import install_demo
from .jobs import JobWorker, real_deps
from .lyrics import LyricsValidationError, validate_document
from .pipeline.download import URL_PLACEHOLDER_TITLE, validate_youtube_url
from .pipeline.interfaces import PipelineDeps
from .pipeline.runner import (
    FOUND_LYRICS_FILE,
    INSTRUMENTAL_FILE,
    LYRICS_FILE,
    TRANSCRIPT_FILE,
    VOCALS_FILE,
    write_json_atomic,
)

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
MEDIA_FILES = {INSTRUMENTAL_FILE: "audio/mp4", VOCALS_FILE: "audio/mp4"}
LANGUAGE_PATTERN = re.compile(r"[a-z]{2,3}")
CHUNK = 1024 * 1024


class SongPatch(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    artist: str | None = Field(default=None, max_length=200)
    lyrics_offset: float | None = Field(default=None, ge=-10, le=10)
    vocals_volume: float | None = Field(default=None, ge=0, le=1)


class UrlRequest(BaseModel):
    url: str = Field(max_length=500)
    title: str = Field(default="", max_length=200)
    artist: str = Field(default="", max_length=200)
    language: str = "auto"
    lyrics: str = Field(default="", max_length=50_000)
    lookup: bool = True  # Songtext online suchen (LRCLIB)


class ClientLog(BaseModel):
    """Meldung der Oberflaeche fuer die Fehlersuche (landet nur im lokalen Protokoll)."""

    source: str = Field(max_length=20, pattern="^[a-z]+$")
    event: str = Field(max_length=40)
    data: dict[str, Any] = Field(default_factory=dict)


class ReprocessRequest(BaseModel):
    # lyrics     = nur den Text neu aufbereiten (Whisper-Ergebnis wiederverwenden)
    # transcribe = Text neu erkennen (z. B. andere Sprache), Stimmtrennung behalten
    # full       = alles von vorn
    mode: str = Field(default="lyrics", pattern="^(lyrics|transcribe|full)$")
    language: str | None = None  # "auto" oder Sprachcode; None = unveraendert
    lyrics: str | None = Field(default=None, max_length=50_000)  # None = unveraendert, "" = entfernen
    lookup: bool | None = None  # Songtext online suchen; None = unveraendert


def parse_language(value: str | None) -> str | None:
    """'' / 'auto' -> None (automatisch), sonst ein Sprachcode wie 'de'."""
    cleaned = (value or "").strip().lower()
    if cleaned in ("", "auto"):
        return None
    if not LANGUAGE_PATTERN.fullmatch(cleaned):
        raise HTTPException(422, "Ungültiger Sprachcode. Erwartet wird z. B. 'de' oder 'en'.")
    return cleaned


def create_app(
    settings: Settings | None = None,
    deps: PipelineDeps | None = None,
    start_worker: bool = True,
) -> FastAPI:
    settings = settings or load_settings()
    settings.songs_dir.mkdir(parents=True, exist_ok=True)
    db = Database(settings.db_path)
    if deps is None:
        if settings.fake_pipeline:
            from .pipeline.fake import fake_deps

            deps = fake_deps(delay=3.0)
        else:
            deps = real_deps(settings)
    worker = JobWorker(db, settings, deps)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        requeued = db.requeue_interrupted()
        if requeued:
            log.info("%d unterbrochene(r) Job(s) neu eingereiht.", requeued)
        if settings.demo_song:
            install_demo(db, settings)
        if start_worker:
            worker.start()
        yield
        worker.stop()

    app = FastAPI(title="Karaoke", lifespan=lifespan, docs_url="/api/docs", redoc_url=None)
    app.state.settings = settings
    app.state.db = db
    app.state.worker = worker

    # ------------------------------------------------------------ Hilfen

    def song_dir(song_id: str) -> Path:
        return settings.songs_dir / song_id

    def require_song(song_id: str) -> dict[str, Any]:
        song = db.get_song(song_id)
        if song is None:
            raise HTTPException(404, "Song nicht gefunden.")
        return song

    def view(song: dict[str, Any], queue: dict[str, int] | None = None) -> dict[str, Any]:
        directory = song_dir(song["id"])
        queue = db.queue_positions() if queue is None else queue
        data = {key: song[key] for key in (
            "id", "title", "artist", "original_filename", "status", "language_requested",
            "language", "duration", "lyrics_offset", "vocals_volume", "is_demo", "created_at",
            "source_url", "lyrics_lookup",
        )}
        data["has_user_lyrics"] = bool((song.get("user_lyrics") or "").strip())
        data["has_lyrics"] = (directory / LYRICS_FILE).is_file()
        data["has_audio"] = (directory / INSTRUMENTAL_FILE).is_file()
        data["has_transcript"] = (directory / TRANSCRIPT_FILE).is_file()
        data["queue_position"] = queue.get(song["id"])
        data["job"] = db.latest_job(song["id"])
        return data

    # ---------------------------------------------------------------- API

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        return {
            "platform": settings.platform_name,
            "fake_pipeline": settings.fake_pipeline,
            "llm_model": settings.llm_file if settings.llm_enabled else "",
            "llm_enabled": settings.llm_enabled,
            "whisper_model": settings.whisper_model,
            "demucs_model": settings.demucs_model,
            "processing": worker.current_song_id,
            "queued": len(db.queue_positions()),
            "allowed_extensions": list(ALLOWED_EXTENSIONS),
            "max_upload_mb": settings.max_upload_mb,
            "url_download": deps.downloader is not None,
            "lyrics_lookup": deps.lyrics_finder is not None,
            "max_download_minutes": settings.max_download_minutes,
        }

    @app.post("/api/log", status_code=204)
    def client_log(entry: ClientLog) -> None:
        details = json.dumps(entry.data, ensure_ascii=False, default=str)[:600]
        # Zeilenumbrueche entfernen, damit eine Meldung genau eine Protokollzeile bleibt
        event = " ".join(entry.event.split())
        log.info("Meldung von %s: %s %s", entry.source, event, " ".join(details.split()))

    @app.get("/api/songs")
    def list_songs() -> list[dict[str, Any]]:
        queue = db.queue_positions()
        return [view(song, queue) for song in db.list_songs()]

    @app.post("/api/songs", status_code=201)
    async def upload_song(
        file: UploadFile = File(...),
        title: str = Form(""),
        artist: str = Form(""),
        language: str = Form("auto"),
        lyrics: str = Form(""),
        lookup: str = Form("1"),
    ) -> dict[str, Any]:
        filename = Path(file.filename or "").name
        extension = Path(filename).suffix.lower()
        if extension not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                415, "Dateityp nicht unterstützt. Erlaubt sind: " + ", ".join(ALLOWED_EXTENSIONS)
            )
        if len(lyrics) > 50_000:
            raise HTTPException(413, "Der eingefügte Songtext ist zu lang.")
        requested = parse_language(language)
        song = db.create_song(
            title=title.strip()[:200] or Path(filename).stem or "Unbenannt",
            artist=artist.strip()[:200],
            original_filename=filename,
            language_requested=requested,
            user_lyrics=lyrics.strip() or None,
            source_file=f"source{extension}",
            lyrics_lookup=int(lookup.strip().lower() in ("1", "true", "on", "yes")),
        )
        directory = song_dir(song["id"])
        directory.mkdir(parents=True, exist_ok=True)
        limit = settings.max_upload_mb * 1024 * 1024
        written = 0
        try:
            with open(directory / f"source{extension}", "wb") as target:
                while chunk := await file.read(CHUNK):
                    written += len(chunk)
                    if written > limit:
                        raise HTTPException(
                            413, f"Die Datei ist größer als {settings.max_upload_mb} MB."
                        )
                    target.write(chunk)
            if written == 0:
                raise HTTPException(400, "Die Datei ist leer.")
        except BaseException:
            shutil.rmtree(directory, ignore_errors=True)
            db.delete_song(song["id"])
            raise
        worker.enqueue(song["id"])
        return view(require_song(song["id"]))

    @app.post("/api/songs/url", status_code=201)
    def add_song_from_url(body: UrlRequest) -> dict[str, Any]:
        """Legt einen Song aus einem YouTube-Link an; geladen wird im Hintergrund-Job."""
        if deps.downloader is None:
            raise HTTPException(501, "Das Herunterladen per Link ist nicht eingerichtet (yt-dlp fehlt).")
        try:
            url = validate_youtube_url(body.url)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        song = db.create_song(
            title=body.title.strip() or URL_PLACEHOLDER_TITLE,
            artist=body.artist.strip(),
            original_filename="YouTube",
            language_requested=parse_language(body.language),
            user_lyrics=body.lyrics.strip() or None,
            source_url=url,
            lyrics_lookup=int(body.lookup),
        )
        song_dir(song["id"]).mkdir(parents=True, exist_ok=True)
        worker.enqueue(song["id"])
        return view(require_song(song["id"]))

    @app.get("/api/songs/{song_id}")
    def get_song(song_id: str) -> dict[str, Any]:
        data = view(require_song(song_id))
        data["user_lyrics"] = require_song(song_id).get("user_lyrics") or ""
        return data

    @app.patch("/api/songs/{song_id}")
    def patch_song(song_id: str, patch: SongPatch) -> dict[str, Any]:
        require_song(song_id)
        fields = patch.model_dump(exclude_none=True)
        if "title" in fields:
            fields["title"] = fields["title"].strip() or "Unbenannt"
        db.update_song(song_id, **fields)
        return view(require_song(song_id))

    @app.delete("/api/songs/{song_id}", status_code=204)
    def delete_song(song_id: str) -> None:
        require_song(song_id)
        if worker.current_song_id == song_id:
            raise HTTPException(409, "Der Song wird gerade verarbeitet und kann noch nicht gelöscht werden.")
        db.delete_song(song_id)
        shutil.rmtree(song_dir(song_id), ignore_errors=True)

    @app.get("/api/songs/{song_id}/lyrics")
    def get_lyrics(song_id: str) -> JSONResponse:
        require_song(song_id)
        path = song_dir(song_id) / LYRICS_FILE
        if not path.is_file():
            raise HTTPException(404, "Für diesen Song gibt es noch keinen Text.")
        return JSONResponse(json.loads(path.read_text(encoding="utf-8")))

    @app.put("/api/songs/{song_id}/lyrics")
    async def put_lyrics(song_id: str, request: Request) -> dict[str, Any]:
        require_song(song_id)
        if db.has_open_job(song_id):
            raise HTTPException(409, "Der Song wird gerade verarbeitet.")
        try:
            body = await request.json()
        except ValueError as exc:
            raise HTTPException(400, "Kein gültiges JSON.") from exc
        path = song_dir(song_id) / LYRICS_FILE
        keep: dict[str, Any] = {}
        if path.is_file():
            old = json.loads(path.read_text(encoding="utf-8"))
            keep = {k: v for k, v in old.items() if k in ("llm", "alignment", "demo")}
        try:
            document = validate_document(body, keep)
        except LyricsValidationError as exc:
            raise HTTPException(422, str(exc)) from exc
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(path, document)
        return document

    @app.post("/api/songs/{song_id}/reprocess", status_code=202)
    def reprocess(song_id: str, body: ReprocessRequest) -> dict[str, Any]:
        song = require_song(song_id)
        if song["is_demo"]:
            raise HTTPException(400, "Der Beispielsong hat keine Originaldatei und kann nicht neu verarbeitet werden.")
        if db.has_open_job(song_id):
            raise HTTPException(409, "Für diesen Song läuft bereits eine Verarbeitung.")
        fields: dict[str, Any] = {}
        if body.language is not None:
            fields["language_requested"] = parse_language(body.language)
        if body.lyrics is not None:
            fields["user_lyrics"] = body.lyrics.strip() or None
        if body.lookup is not None:
            fields["lyrics_lookup"] = int(body.lookup)
            if not body.lookup:
                (song_dir(song_id) / FOUND_LYRICS_FILE).unlink(missing_ok=True)
        db.update_song(song_id, **fields)
        directory = song_dir(song_id)
        if body.mode in ("transcribe", "full"):
            (directory / TRANSCRIPT_FILE).unlink(missing_ok=True)
        if body.mode == "full":
            (directory / INSTRUMENTAL_FILE).unlink(missing_ok=True)
            (directory / VOCALS_FILE).unlink(missing_ok=True)
        worker.enqueue(song_id)
        return view(require_song(song_id))

    # -------------------------------------------------------------- Medien

    @app.get("/media/{song_id}/{name}")
    def media(song_id: str, name: str) -> FileResponse:
        if name not in MEDIA_FILES:
            raise HTTPException(404, "Unbekannte Datei.")
        require_song(song_id)
        path = song_dir(song_id) / name
        if not path.is_file():
            raise HTTPException(404, "Die Audiodatei ist noch nicht fertig.")
        return FileResponse(path, media_type=MEDIA_FILES[name], headers={"Cache-Control": "no-cache"})

    # ------------------------------------------------------------ Frontend

    def page(name: str) -> FileResponse:
        return FileResponse(STATIC_DIR / name, headers={"Cache-Control": "no-cache"})

    @app.get("/", include_in_schema=False)
    def index_page() -> FileResponse:
        return page("index.html")

    @app.get("/player", include_in_schema=False)
    def player_page() -> FileResponse:
        return page("player.html")

    @app.get("/editor", include_in_schema=False)
    def editor_page() -> FileResponse:
        return page("editor.html")

    @app.middleware("http")
    async def no_cache_static(request: Request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app
