from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np
import pytest

from karaoke.config import Settings, load_settings
from karaoke.lyrics import Word


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Einstellungen mit Daten- und Modellordner im Testverzeichnis, ohne Beispielsong."""
    return load_settings(
        env={
            "DATA_DIR": str(tmp_path / "data"),
            "MODELS_DIR": str(tmp_path / "models"),
            "DEMO_SONG": "0",
        },
        env_file=tmp_path / "keine.env",
    )


def make_wav_bytes(seconds: float = 2.0, rate: int = 44100, channels: int = 2) -> bytes:
    """Kurzer Sinuston als WAV-Datei im Speicher."""
    t = np.arange(int(seconds * rate)) / rate
    mono = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype("<i2")
    frames = np.repeat(mono[:, None], channels, axis=1)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(frames.tobytes())
    return buffer.getvalue()


@pytest.fixture
def wav_bytes() -> bytes:
    return make_wav_bytes()


def words(*items: tuple[str, float, float]) -> list[Word]:
    return [Word(text=text, start=start, end=end) for text, start, end in items]


def evenly(text: str, start: float = 1.0, length: float = 0.4, gap: float = 0.1) -> list[Word]:
    """Woerter eines Satzes in gleichmaessigem Abstand."""
    result = []
    t = start
    for token in text.split():
        result.append(Word(text=token, start=round(t, 3), end=round(t + length, 3)))
        t += length + gap
    return result
