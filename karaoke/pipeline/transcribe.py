"""Schritt 3: isolierte Gesangsspur mit faster-whisper transkribieren.

faster-whisper (CTranslate2) laeuft unter Windows zuverlaessig auf der CPU. Eine
Grafikkarte nutzt es nur mit NVIDIA und passenden CUDA-12-Bibliotheken; das ist hier
nicht Standard (WHISPER_DEVICE in .env), und bei einem Fehler geht es auf der CPU weiter.
"""

from __future__ import annotations

import gc
import logging
import os
from pathlib import Path

import numpy as np

from ..lyrics import words_from_whisper
from ..timing import remove_word_bursts, uncovered_singing_seconds, voiced_clips, voiced_frames
from .ffmpeg import WHISPER_SAMPLE_RATE, read_wav
from .interfaces import Transcript

log = logging.getLogger(__name__)

DETECT_WINDOW_SECONDS = 30
# Bleibt nach dem ersten Durchlauf mehr als dieser Anteil des Gesangs ohne Wort,
# folgt ein zweiter Durchlauf mit anderen Einstellungen.
RETRY_UNCOVERED_SHARE = 0.15


def loudest_window(audio: np.ndarray, rate: int, seconds: int = DETECT_WINDOW_SECONDS) -> np.ndarray:
    """Liefert den Ausschnitt mit der meisten Energie (dort wird am meisten gesungen).

    Whisper erkennt die Sprache nur aus den ersten 30 Sekunden. Bei einem Song mit
    langem Intro ist die Gesangsspur dort still, deshalb waehlen wir den Ausschnitt selbst.
    """
    window = seconds * rate
    if audio.shape[0] <= window:
        return audio
    usable = audio[: (audio.shape[0] // rate) * rate]
    per_second = np.square(usable.astype(np.float64)).reshape(-1, rate).sum(axis=1)
    sums = np.convolve(per_second, np.ones(seconds), mode="valid")
    start = int(np.argmax(sums)) * rate
    return audio[start:start + window]


def _as_whisper_result(segments, language: str | None) -> dict:
    """Bringt die Ausgabe von faster-whisper in die Form, die words_from_whisper erwartet."""
    return {
        "language": language,
        "segments": [
            {"words": [{"word": w.word, "start": w.start, "end": w.end} for w in (segment.words or [])]}
            for segment in segments
        ],
    }


class FasterWhisperTranscriber:
    def __init__(self, model_path: str, device: str = "cpu", compute_type: str = "int8"):
        # lokaler Ordner unter ./models (oder ein Hugging-Face-Name)
        self.model_path = model_path
        self.device = device
        self.compute_type = compute_type
        self.used_device = ""

    def _load(self):
        from faster_whisper import WhisperModel

        threads = max(1, min((os.cpu_count() or 4) // 2, 16))
        wanted = "cuda" if self.device in ("cuda", "auto") else "cpu"
        if wanted == "cuda":
            try:
                model = WhisperModel(self.model_path, device="cuda", compute_type="float16")
                self.used_device = "cuda"
                return model
            except Exception as exc:  # fehlende CUDA-Bibliotheken, keine NVIDIA-Karte ...
                log.warning("Whisper auf der Grafikkarte nicht möglich (%s), nutze die CPU.", exc)
        self.used_device = "cpu"
        return WhisperModel(self.model_path, device="cpu", compute_type=self.compute_type, cpu_threads=threads)

    def transcribe(self, wav_16k_mono: Path, language: str | None) -> Transcript:
        try:
            import faster_whisper  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("faster-whisper ist nicht installiert. start.bat richtet es ein.") from exc

        audio, rate = read_wav(wav_16k_mono)
        if rate != WHISPER_SAMPLE_RATE:
            raise RuntimeError(f"Whisper erwartet {WHISPER_SAMPLE_RATE} Hz, die Datei hat {rate} Hz.")
        samples = audio.mean(axis=0).astype(np.float32)

        # Whisper bekommt nur die Abschnitte, in denen wirklich gesungen wird. In langen
        # stillen Passagen verliert es sonst den Faden und gibt spaeter Dutzende Woerter
        # auf einmal aus.
        voiced = voiced_frames(samples, rate)
        clips = voiced_clips(voiced)
        if not clips:
            return Transcript(language=language, words=[], note="kein Gesang in der Spur")
        sung_seconds = sum(end - start for start, end in clips)

        common = dict(
            beam_size=5,
            # Bei Gesang fuehrt der Rueckgriff auf den vorigen Text leicht zu Wiederholungsschleifen.
            condition_on_previous_text=False,
            vad_filter=False,
        )
        note = ""
        model = self._load()
        try:
            if language is None:
                _segments, info = model.transcribe(loudest_window(samples, rate), **common)
                language = info.language
                log.info("Sprache automatisch erkannt: %s", language)
            full = dict(
                word_timestamps=True, language=language,
                clip_timestamps=[t for clip in clips for t in clip], **common,
            )
            segments, _info = model.transcribe(samples, **full)
            words = words_from_whisper(_as_whisper_result(list(segments), language))
            uncovered = uncovered_singing_seconds(words, voiced)
            if uncovered > RETRY_UNCOVERED_SHARE * sung_seconds:
                # Zweiter Versuch: Abschnitte ueberspringen, die Whisper fuer still haelt.
                # Das hilft bei manchen Songs deutlich und schadet bei anderen, deshalb
                # zaehlt am Ende, welcher Durchlauf weniger Gesang ohne Wort laesst.
                segments, _info = model.transcribe(samples, hallucination_silence_threshold=2.0, **full)
                second_words = words_from_whisper(_as_whisper_result(list(segments), language))
                second_uncovered = uncovered_singing_seconds(second_words, voiced)
                log.info("Gesang ohne Wort: 1. Durchlauf %.1f s, 2. Durchlauf %.1f s", uncovered, second_uncovered)
                if second_uncovered < uncovered:
                    words = second_words
                    note = f"zweiter Durchlauf gewählt ({second_uncovered:.0f} statt {uncovered:.0f} s Gesang ohne Wort)"
                else:
                    note = "zweiter Durchlauf brachte keine Verbesserung"
        finally:
            # Modell entladen, bevor der naechste Schritt sein Modell laedt
            del model
            gc.collect()
        words, removed = remove_word_bursts(words)
        if removed:
            note = (note + "; " if note else "") + f"{removed} Wörter aus einem Wortschwall entfernt"
        device_note = "Grafikkarte" if self.used_device == "cuda" else "CPU"
        note = f"{device_note}; {note}" if note else device_note
        return Transcript(language=language, words=words, note=note)
