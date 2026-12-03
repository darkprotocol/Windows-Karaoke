"""Schnittstellen der drei Modell-Schritte.

Regel fuer alle Implementierungen: Das Modell wird erst im Schritt geladen
und danach wieder entladen, damit nie zwei Modelle gleichzeitig im Speicher
liegen.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

from ..llm_merge import LyricsLLM
from ..lyrics import Word

Progress = Callable[[float], None]


@dataclass
class SeparationInfo:
    device: str  # tatsaechlich genutztes Geraet: cuda | cpu
    note: str = ""


@dataclass
class DownloadInfo:
    path: Path  # heruntergeladene Datei im Song-Ordner
    title: str = ""
    artist: str = ""
    duration: float | None = None


@dataclass
class FoundLyrics:
    """Ein online gefundener Songtext."""

    text: str                              # eine Gesangszeile pro Textzeile
    line_times: list[float] | None = None  # Startzeit je Zeile, falls bekannt
    track: str = ""
    artist: str = ""
    duration: float | None = None
    source: str = "lrclib"


@dataclass
class Transcript:
    language: str | None
    words: list[Word] = field(default_factory=list)
    note: str = ""  # Hinweis fuer die Statusanzeige


class Separator(Protocol):
    def separate(
        self, wav_path: Path, vocals_out: Path, instrumental_out: Path, progress: Progress
    ) -> SeparationInfo:
        """Trennt eine 44,1-kHz-Stereo-WAV in Gesang und Instrumental (beides WAV)."""
        ...


class Downloader(Protocol):
    def download(self, url: str, target_dir: Path, progress: Progress) -> DownloadInfo:
        """Laedt die Tonspur als target_dir/source.<ext> und liefert Titel und Interpret."""
        ...


class LyricsFinder(Protocol):
    def find(self, title: str, artist: str, duration: float | None) -> FoundLyrics | None:
        """Sucht den Songtext online. None, wenn nichts Passendes gefunden wurde."""
        ...


class Transcriber(Protocol):
    def transcribe(self, wav_16k_mono: Path, language: str | None) -> Transcript:
        """Transkribiert eine 16-kHz-Mono-WAV mit Wort-Zeitstempeln.

        `language=None` bedeutet automatische Erkennung.
        """
        ...


@dataclass
class PipelineDeps:
    """Fabriken statt fertiger Objekte: geladen wird erst, wenn der Schritt dran ist."""

    separator: Callable[[], Separator]
    transcriber: Callable[[], Transcriber]
    # Kontextmanager: __enter__ laedt das Modell, __exit__ entlaedt es. None = kein LLM.
    llm: Callable[[], AbstractContextManager[LyricsLLM]] | None
    # Optional: Download per Link (YouTube). None = Funktion nicht verfuegbar.
    downloader: Callable[[], Downloader] | None = None
    # Optional: Songtext online suchen. None = Funktion abgeschaltet.
    lyrics_finder: Callable[[], LyricsFinder] | None = None
