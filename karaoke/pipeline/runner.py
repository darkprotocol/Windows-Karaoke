"""Ablauf der fuenf Schritte fuer einen Song.

Dateien im Song-Ordner (data/songs/<id>/):
    source.<ext>      hochgeladene Originaldatei
    instrumental.m4a  Instrumentalspur fuer den Player
    vocals.m4a        isolierter Gesang (zum Dazumischen)
    transcript.json   rohe Whisper-Woerter mit Zeitstempeln
    lyrics.json       Endergebnis: Zeilen > Woerter > Start/Ende
    work/             Zwischendateien, werden am Ende geloescht

Schritte, deren Ergebnis schon vorliegt, werden uebersprungen. So kostet
"nur den Text neu ausrichten" keine erneute Stimmtrennung.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

from ..alignment import align_lyrics, align_with_line_times, parse_lyrics_text
from ..llm_merge import correct_and_split, fallback_lines
from ..lyrics import Word, lines_to_document
from ..timing import snap_words_to_voice, voiced_frames_from_wav
from .ffmpeg import convert_to_wav, encode_m4a, to_mono_16k, wav_duration
from .download import URL_PLACEHOLDER_TITLE
from .interfaces import FoundLyrics, PipelineDeps, Transcript

log = logging.getLogger(__name__)

DOWNLOAD_STEP = ("download", "Herunterladen")
STEP_DEFS: list[tuple[str, str]] = [
    ("convert", "Umwandeln"),
    ("separate", "Gesang trennen"),
    ("transcribe", "Text erkennen"),
    ("lyrics", "Text aufbereiten"),
    ("save", "Speichern"),
]

INSTRUMENTAL_FILE = "instrumental.m4a"
VOCALS_FILE = "vocals.m4a"
TRANSCRIPT_FILE = "transcript.json"
LYRICS_FILE = "lyrics.json"
FOUND_LYRICS_FILE = "found_lyrics.json"
# Unter diesem Anteil wiedergefundener Woerter gilt ein online gefundener Text als falsches Lied
MIN_FOUND_MATCH = 0.25


def new_steps(with_download: bool = False) -> list[dict[str, Any]]:
    """Die Schritte eines Jobs. Songs aus einem Link bekommen vorab "Herunterladen"."""
    definitions = ([DOWNLOAD_STEP] if with_download else []) + STEP_DEFS
    return [
        {"key": key, "label": label, "status": "pending", "progress": None, "seconds": None, "detail": ""}
        for key, label in definitions
    ]


class StepReporter(Protocol):
    def start(self, key: str) -> None: ...
    def progress(self, key: str, fraction: float) -> None: ...
    def finish(self, key: str, detail: str = "", skipped: bool = False) -> None: ...


@dataclass
class PipelineResult:
    language: str | None
    duration: float | None
    lyrics: dict[str, Any]


def write_json_atomic(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def find_source(song_dir: Path, song: dict[str, Any]) -> Path | None:
    name = song.get("source_file") or ""
    if name and (song_dir / name).is_file():
        return song_dir / name
    candidates = [p for p in sorted(song_dir.glob("source.*")) if not p.name.endswith(".part")]
    return candidates[0] if candidates else None


def load_transcript(path: Path, requested: str | None) -> Transcript | None:
    """Liefert ein gespeichertes Transkript, wenn es zur gewuenschten Sprache passt."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (data.get("language_requested") or None) != requested:
            return None
        words = [Word(text=w["text"], start=float(w["start"]), end=float(w["end"])) for w in data["words"]]
        return Transcript(language=data.get("language"), words=words)
    except (ValueError, KeyError, TypeError):
        log.warning("Transkript %s ist unlesbar und wird neu erzeugt.", path)
        return None


def run_pipeline(
    song: dict[str, Any],
    song_dir: Path,
    deps: PipelineDeps,
    reporter: StepReporter,
    llm_enabled: bool = True,
    on_metadata: Callable[[dict[str, str]], None] | None = None,
) -> PipelineResult:
    """`on_metadata` erhaelt Titel und Interpret, sobald ein Download sie geliefert hat."""
    work = song_dir / "work"
    instrumental = song_dir / INSTRUMENTAL_FILE
    vocals = song_dir / VOCALS_FILE
    transcript_path = song_dir / TRANSCRIPT_FILE
    requested = song.get("language_requested") or None
    duration = song.get("duration")
    title, artist = song.get("title") or "", song.get("artist") or ""

    try:
        # ---- 0: Herunterladen (nur Songs aus einem Link) -------------------
        source = find_source(song_dir, song)
        source_url = song.get("source_url") or ""
        if source_url:
            if source is not None or (instrumental.is_file() and vocals.is_file()):
                reporter.finish("download", "bereits vorhanden", skipped=True)
            elif deps.downloader is None:
                raise RuntimeError("Das Herunterladen per Link ist nicht eingerichtet.")
            else:
                reporter.start("download")
                info = deps.downloader().download(
                    source_url, song_dir, lambda fraction: reporter.progress("download", fraction)
                )
                source = info.path
                if on_metadata is not None:
                    on_metadata({"title": info.title, "artist": info.artist})
                # Titel und Interpret aus dem Video gelten auch fuer die Songtext-Suche
                if info.title and title == URL_PLACEHOLDER_TITLE:
                    title = info.title
                if info.artist and not artist:
                    artist = info.artist
                reporter.finish("download", info.title or source.name)

        # ---- 1 + 2: Umwandeln und Gesang trennen ---------------------------
        if instrumental.is_file() and vocals.is_file():
            reporter.finish("convert", "bereits vorhanden", skipped=True)
            reporter.finish("separate", "bereits vorhanden", skipped=True)
        else:
            reporter.start("convert")
            source_wav = work / "source.wav"
            if source is None:
                raise FileNotFoundError("Die Originaldatei fehlt.")
            convert_to_wav(source, source_wav)
            duration = wav_duration(source_wav)
            reporter.finish("convert", f"{duration:.0f} s Audio")

            reporter.start("separate")
            info = deps.separator().separate(
                source_wav,
                work / "vocals.wav",
                work / "instrumental.wav",
                lambda fraction: reporter.progress("separate", fraction),
            )
            # erst in Zwischendateien kodieren, dann umbenennen: so gelten halbfertige
            # Dateien nach einem Abbruch nie als "bereits vorhanden"
            encode_m4a(work / "vocals.wav", work / VOCALS_FILE)
            encode_m4a(work / "instrumental.wav", work / INSTRUMENTAL_FILE)
            os.replace(work / VOCALS_FILE, vocals)
            os.replace(work / INSTRUMENTAL_FILE, instrumental)
            detail = f"Gerät: {info.device}"
            if info.note:
                detail += f" ({info.note})"
            reporter.finish("separate", detail)

        # ---- 3: Text erkennen ---------------------------------------------
        transcript = load_transcript(transcript_path, requested)
        if transcript is not None:
            reporter.finish("transcribe", "bereits vorhanden", skipped=True)
        else:
            reporter.start("transcribe")
            mono = work / "vocals16k.wav"
            vocals_wav = work / "vocals.wav"
            to_mono_16k(vocals_wav if vocals_wav.is_file() else vocals, mono)
            transcript = deps.transcriber().transcribe(mono, requested)
            write_json_atomic(transcript_path, {
                "language_requested": requested,
                "language": transcript.language,
                "words": [w.to_dict() for w in transcript.words],
            })
            detail = f"{len(transcript.words)} Wörter, Sprache: {transcript.language or '?'}"
            if transcript.note:
                detail += f"; {transcript.note}"
            reporter.finish("transcribe", detail)
        language = requested or transcript.language
        words = transcript.words

        # ---- 4: Text aufbereiten ------------------------------------------
        reporter.start("lyrics")
        # Wortzeiten an den hoerbaren Gesang ruecken (Whisper schlaegt Pausen gern
        # dem naechsten Wort zu). transcript.json bleibt dabei das rohe Ergebnis.
        voiced = _voiced_frames(work, vocals)
        snapped = 0
        if voiced is not None:
            words, snapped = snap_words_to_voice(words, voiced)
        user_lyrics = (song.get("user_lyrics") or "").strip()
        lyric_lines = parse_lyrics_text(user_lyrics) if user_lyrics else []
        found_doc = None
        lookup_note = ""
        if words and not lyric_lines and song.get("lyrics_lookup") and deps.lyrics_finder is not None:
            found_doc, lookup_note = _lyrics_from_lookup(
                song_dir, title, artist, duration, words, voiced, language, deps
            )
        if found_doc is not None:
            doc, detail = found_doc, lookup_note
        elif not words:
            doc = lines_to_document([], language, "empty")
            detail = "Kein Gesang erkannt, der Song hat keinen Text."
        elif lyric_lines:
            # Der eingefuegte Text ist massgeblich, das LLM wird dafuer nicht gebraucht.
            aligned = align_lyrics(lyric_lines, words, duration)
            aligned_lines = aligned.lines
            if voiced is not None:
                # auch geschaetzte Woerter (ohne Whisper-Treffer) an den Gesang ruecken
                flat, extra = snap_words_to_voice([w for line in aligned_lines for w in line], voiced)
                snapped += extra
                aligned_lines, cursor = [], 0
                for line in aligned.lines:
                    aligned_lines.append(flat[cursor:cursor + len(line)])
                    cursor += len(line)
            doc = lines_to_document(
                aligned_lines, language, "user_lyrics",
                {"alignment": {"matched": aligned.matched, "total": aligned.total}},
            )
            detail = f"Eigener Text ausgerichtet, {aligned.ratio:.0%} der Wörter direkt gefunden"
            if aligned.ratio < 0.3:
                detail += ". Der Text passt kaum zur Aufnahme, bitte prüfen."
        else:
            doc, detail = _lyrics_from_whisper(words, language, deps, reporter, llm_enabled)
            if lookup_note:
                detail = f"{lookup_note}; {detail}"
        if snapped:
            detail += f"; {snapped} Wortzeiten an den Gesang angepasst"
            doc["timing_snapped"] = snapped
        reporter.finish("lyrics", detail)

        # ---- 5: Speichern -------------------------------------------------
        reporter.start("save")
        write_json_atomic(song_dir / LYRICS_FILE, doc)
        reporter.finish("save", f"{len(doc['lines'])} Zeilen")
        return PipelineResult(language=language, duration=duration, lyrics=doc)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _find_lyrics(song_dir: Path, title: str, artist: str, duration: float | None, deps: PipelineDeps):
    """Fragt die Songtext-Suche und merkt sich einen Treffer, damit nicht erneut gefragt wird."""
    cache = song_dir / FOUND_LYRICS_FILE
    query = {"title": title, "artist": artist}
    if cache.is_file():
        try:
            data = json.loads(cache.read_text(encoding="utf-8"))
            if data.get("query") == query:
                return FoundLyrics(**data["found"])
        except (ValueError, KeyError, TypeError):
            log.warning("Gemerkter Songtext unlesbar, es wird neu gesucht.")
    try:
        found = deps.lyrics_finder().find(title, artist, duration)
    except Exception:  # die Suche darf die Verarbeitung nie abbrechen
        log.warning("Songtext-Suche fehlgeschlagen, es geht ohne weiter.", exc_info=True)
        return None
    if found is not None:
        write_json_atomic(cache, {"query": query, "found": found.__dict__})
    return found


def _lyrics_from_lookup(song_dir, title, artist, duration, words, voiced, language, deps):
    """Online gefundenen Text auf die Aufnahme ausrichten. Rueckgabe: (Dokument oder None, Hinweis)."""
    found = _find_lyrics(song_dir, title, artist, duration, deps)
    if found is None:
        return None, "online kein Songtext gefunden"
    raw_lines = [line for line in found.text.splitlines()]
    lyric_lines: list[list[str]] = []
    times: list[float] = []
    use_times = found.line_times is not None and len(found.line_times) == len(raw_lines)
    for index, raw in enumerate(raw_lines):
        parsed = parse_lyrics_text(raw)
        if parsed:
            lyric_lines.append(parsed[0])
            if use_times:
                times.append(found.line_times[index])
    if not lyric_lines:
        return None, "online gefundener Songtext war leer"
    if use_times:
        aligned = align_with_line_times(lyric_lines, times, words, duration, voiced)
    else:
        aligned = align_lyrics(lyric_lines, words, duration)
    label = f"{found.artist} – {found.track}".strip(" –")
    if aligned.ratio < MIN_FOUND_MATCH:
        # vermutlich ein anderes Lied oder eine andere Fassung: lieber die eigene Erkennung
        (song_dir / FOUND_LYRICS_FILE).unlink(missing_ok=True)
        return None, f"online gefundener Text ({label}) passte nicht zur Aufnahme ({aligned.ratio:.0%})"
    lines = aligned.lines
    snapped = 0
    if voiced is not None:
        flat, snapped = snap_words_to_voice([w for line in lines for w in line], voiced)
        lines, cursor = [], 0
        for line in aligned.lines:
            lines.append(flat[cursor:cursor + len(line)])
            cursor += len(line)
    doc = lines_to_document(lines, language, "lrclib", {
        "lookup": {
            "track": found.track, "artist": found.artist, "line_times": aligned.anchored,
            "offset": aligned.offset, "repaired_lines": aligned.repaired,
        },
        "alignment": {"matched": aligned.matched, "total": aligned.total},
    })
    detail = f"Songtext von LRCLIB ({label}), {aligned.ratio:.0%} der Wörter direkt gefunden"
    if aligned.anchored:
        detail += f", mit Zeilenzeiten ({aligned.repaired} Zeilen danach gesetzt)"
    return doc, detail


def _voiced_frames(work: Path, vocals_m4a: Path):
    """Wo wird in der Gesangsspur gesungen? None, wenn sich das nicht ermitteln laesst."""
    try:
        mono = work / "vocals16k.wav"
        if not mono.is_file():
            to_mono_16k(vocals_m4a, mono)
        return voiced_frames_from_wav(mono)
    except Exception:
        log.warning("Gesangsspur konnte nicht ausgewertet werden, Wortzeiten bleiben unveraendert.", exc_info=True)
        return None


def _lyrics_from_whisper(
    words: list[Word],
    language: str | None,
    deps: PipelineDeps,
    reporter: StepReporter,
    llm_enabled: bool,
) -> tuple[dict[str, Any], str]:
    if deps.llm is None or not llm_enabled:
        lines = fallback_lines(words)
        return lines_to_document(lines, language, "whisper"), "Ohne LLM: Text unkorrigiert"
    try:
        with deps.llm() as llm:
            merged = correct_and_split(
                words, llm, language, lambda fraction: reporter.progress("lyrics", fraction)
            )
    except Exception as exc:  # Modell fehlt, laedt nicht, zu wenig Speicher ...
        log.exception("LLM-Schritt fehlgeschlagen, nutze den unkorrigierten Text.")
        lines = fallback_lines(words)
        doc = lines_to_document(lines, language, "whisper", {"llm_error": str(exc)[:300]})
        return doc, f"LLM nicht nutzbar, Text unkorrigiert: {str(exc)[:160]}"
    stats = merged.stats
    backend = getattr(llm, "backend", "")
    doc = lines_to_document(merged.lines, language, "whisper+llm", {"llm": stats.to_dict()})
    detail = f"{stats.corrections} Korrekturen, {len(merged.lines)} Zeilen"
    if backend == "cpu":
        detail += " (Sprachmodell auf der CPU)"
    elif backend:
        name = getattr(llm, "device_name", "")
        detail += f" (Sprachmodell auf der Grafikkarte{': ' + name if name else ''})"
    if stats.chunks_failed:
        detail += f"; {stats.chunks_failed} von {stats.chunks} Abschnitten unkorrigiert (ungültige Antwort)"
    return doc, detail
