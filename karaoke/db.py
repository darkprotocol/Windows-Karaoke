"""SQLite-Zugriff: Songs und Verarbeitungs-Jobs.

Jeder Aufruf oeffnet eine eigene Verbindung; so ist die Klasse ohne Sperren
aus dem Web-Server und dem Worker-Thread nutzbar.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS songs (
    id                 TEXT PRIMARY KEY,
    title              TEXT NOT NULL,
    artist             TEXT NOT NULL DEFAULT '',
    original_filename  TEXT NOT NULL DEFAULT '',
    source_file        TEXT NOT NULL DEFAULT '',
    status             TEXT NOT NULL DEFAULT 'queued',
    language_requested TEXT,
    language           TEXT,
    user_lyrics        TEXT,
    duration           REAL,
    lyrics_offset      REAL NOT NULL DEFAULT 0,
    vocals_volume      REAL NOT NULL DEFAULT 0,
    is_demo            INTEGER NOT NULL DEFAULT 0,
    source_url         TEXT,
    lyrics_lookup      INTEGER NOT NULL DEFAULT 0,
    created_at         REAL NOT NULL,
    updated_at         REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    song_id      TEXT NOT NULL REFERENCES songs(id) ON DELETE CASCADE,
    status       TEXT NOT NULL DEFAULT 'queued',
    current_step TEXT,
    steps        TEXT NOT NULL DEFAULT '[]',
    error        TEXT,
    created_at   REAL NOT NULL,
    started_at   REAL,
    finished_at  REAL
);
CREATE INDEX IF NOT EXISTS jobs_song ON jobs(song_id);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status);
"""

MIGRATIONS = [("source_url", "TEXT"), ("lyrics_lookup", "INTEGER NOT NULL DEFAULT 0")]

SONG_STATUSES = ("queued", "processing", "done", "error")
JOB_STATUSES = ("queued", "running", "done", "error")

_SONG_FIELDS = {
    "title", "artist", "original_filename", "source_file", "status", "language_requested",
    "language", "user_lyrics", "duration", "lyrics_offset", "vocals_volume", "is_demo",
    "source_url", "lyrics_lookup",
}
_JOB_FIELDS = {"status", "current_step", "steps", "error", "started_at", "finished_at"}


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.executescript(SCHEMA)
            # Spalten, die nach der ersten Version dazukamen, in bestehenden Datenbanken nachtragen
            existing = {row["name"] for row in con.execute("PRAGMA table_info(songs)")}
            for column, definition in MIGRATIONS:
                if column not in existing:
                    con.execute(f"ALTER TABLE songs ADD COLUMN {column} {definition}")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self.path, timeout=30)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        con.execute("PRAGMA journal_mode = WAL")
        try:
            yield con
            con.commit()
        except BaseException:
            con.rollback()
            raise
        finally:
            con.close()

    # ---------------------------------------------------------------- Songs

    def create_song(
        self,
        title: str,
        artist: str = "",
        original_filename: str = "",
        language_requested: str | None = None,
        user_lyrics: str | None = None,
        song_id: str | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        song_id = song_id or uuid.uuid4().hex[:12]
        now = time.time()
        fields = {
            "id": song_id,
            "title": title,
            "artist": artist,
            "original_filename": original_filename,
            "language_requested": language_requested,
            "user_lyrics": user_lyrics,
            "created_at": now,
            "updated_at": now,
        }
        for key, value in extra.items():
            if key not in _SONG_FIELDS:
                raise KeyError(key)
            fields[key] = value
        columns = ", ".join(fields)
        marks = ", ".join("?" for _ in fields)
        with self._connect() as con:
            con.execute(f"INSERT INTO songs ({columns}) VALUES ({marks})", list(fields.values()))
        song = self.get_song(song_id)
        assert song is not None
        return song

    def get_song(self, song_id: str) -> dict[str, Any] | None:
        with self._connect() as con:
            row = con.execute("SELECT * FROM songs WHERE id = ?", (song_id,)).fetchone()
        return self._song(row) if row else None

    def list_songs(self) -> list[dict[str, Any]]:
        with self._connect() as con:
            rows = con.execute("SELECT * FROM songs ORDER BY created_at DESC").fetchall()
        return [self._song(row) for row in rows]

    def update_song(self, song_id: str, **fields: Any) -> None:
        unknown = set(fields) - _SONG_FIELDS
        if unknown:
            raise KeyError(", ".join(sorted(unknown)))
        if not fields:
            return
        fields["updated_at"] = time.time()
        assignments = ", ".join(f"{key} = ?" for key in fields)
        with self._connect() as con:
            con.execute(
                f"UPDATE songs SET {assignments} WHERE id = ?", [*fields.values(), song_id]
            )

    def delete_song(self, song_id: str) -> bool:
        with self._connect() as con:
            cur = con.execute("DELETE FROM songs WHERE id = ?", (song_id,))
            return cur.rowcount > 0

    @staticmethod
    def _song(row: sqlite3.Row) -> dict[str, Any]:
        song = dict(row)
        song["is_demo"] = bool(song["is_demo"])
        song["lyrics_lookup"] = bool(song["lyrics_lookup"])
        return song

    # ----------------------------------------------------------------- Jobs

    def create_job(self, song_id: str, steps: list[dict[str, Any]]) -> dict[str, Any]:
        with self._connect() as con:
            cur = con.execute(
                "INSERT INTO jobs (song_id, status, steps, created_at) VALUES (?, 'queued', ?, ?)",
                (song_id, json.dumps(steps), time.time()),
            )
            job_id = cur.lastrowid
        job = self.get_job(job_id)
        assert job is not None
        return job

    def get_job(self, job_id: int) -> dict[str, Any] | None:
        with self._connect() as con:
            row = con.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._job(row) if row else None

    def latest_job(self, song_id: str) -> dict[str, Any] | None:
        with self._connect() as con:
            row = con.execute(
                "SELECT * FROM jobs WHERE song_id = ? ORDER BY id DESC LIMIT 1", (song_id,)
            ).fetchone()
        return self._job(row) if row else None

    def has_open_job(self, song_id: str) -> bool:
        with self._connect() as con:
            row = con.execute(
                "SELECT 1 FROM jobs WHERE song_id = ? AND status IN ('queued', 'running') LIMIT 1",
                (song_id,),
            ).fetchone()
        return row is not None

    def claim_next_job(self) -> dict[str, Any] | None:
        """Holt den aeltesten wartenden Job und markiert ihn als laufend (atomar)."""
        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute(
                "SELECT id FROM jobs WHERE status = 'queued' ORDER BY id LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            con.execute(
                "UPDATE jobs SET status = 'running', started_at = ? WHERE id = ?",
                (time.time(), row["id"]),
            )
            job_id = row["id"]
        return self.get_job(job_id)

    def update_job(self, job_id: int, **fields: Any) -> None:
        unknown = set(fields) - _JOB_FIELDS
        if unknown:
            raise KeyError(", ".join(sorted(unknown)))
        if not fields:
            return
        if "steps" in fields and not isinstance(fields["steps"], str):
            fields["steps"] = json.dumps(fields["steps"])
        assignments = ", ".join(f"{key} = ?" for key in fields)
        with self._connect() as con:
            con.execute(f"UPDATE jobs SET {assignments} WHERE id = ?", [*fields.values(), job_id])

    def queue_positions(self) -> dict[str, int]:
        """Song-ID -> Position in der Warteschlange (1 = als naechstes dran)."""
        with self._connect() as con:
            rows = con.execute(
                "SELECT song_id FROM jobs WHERE status = 'queued' ORDER BY id"
            ).fetchall()
        return {row["song_id"]: position for position, row in enumerate(rows, start=1)}

    def requeue_interrupted(self) -> int:
        """Jobs, die beim letzten Beenden mitten in der Arbeit waren, neu einreihen."""
        with self._connect() as con:
            rows = con.execute("SELECT id, song_id, steps FROM jobs WHERE status = 'running'").fetchall()
            for row in rows:
                steps = json.loads(row["steps"])
                for step in steps:
                    if step.get("status") == "running":
                        step.update(status="pending", progress=None)
                con.execute(
                    "UPDATE jobs SET status = 'queued', started_at = NULL, current_step = NULL, "
                    "steps = ? WHERE id = ?",
                    (json.dumps(steps), row["id"]),
                )
                con.execute(
                    "UPDATE songs SET status = 'queued', updated_at = ? WHERE id = ?",
                    (time.time(), row["song_id"]),
                )
            return len(rows)

    @staticmethod
    def _job(row: sqlite3.Row) -> dict[str, Any]:
        job = dict(row)
        job["steps"] = json.loads(job["steps"])
        return job
