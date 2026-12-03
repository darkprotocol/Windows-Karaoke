"""ffmpeg-Aufrufe ueber die Binaerdatei aus dem Paket imageio-ffmpeg sowie
einfaches WAV-Lesen/-Schreiben ohne Zusatzbibliotheken."""

from __future__ import annotations

import subprocess
import wave
from functools import lru_cache
from pathlib import Path

import numpy as np

SAMPLE_RATE = 44100
WHISPER_SAMPLE_RATE = 16000


class FFmpegError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def ffmpeg_exe() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def run_ffmpeg(args: list[str]) -> None:
    command = [ffmpeg_exe(), "-hide_banner", "-nostdin", "-loglevel", "error", "-y", *args]
    result = subprocess.run(command, capture_output=True)
    if result.returncode != 0:
        message = result.stderr.decode("utf-8", errors="replace").strip().splitlines()
        raise FFmpegError("ffmpeg ist fehlgeschlagen: " + " | ".join(message[-3:]))


def convert_to_wav(src: Path, dst: Path) -> None:
    """Beliebige Eingabedatei -> 44,1 kHz, Stereo, 16 Bit PCM."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg([
        "-i", str(src), "-vn", "-map", "0:a:0",
        "-ac", "2", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(dst),
    ])


def to_mono_16k(src: Path, dst: Path) -> None:
    """Eingabe (WAV oder M4A) -> 16 kHz Mono fuer Whisper."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg([
        "-i", str(src), "-vn", "-ac", "1", "-ar", str(WHISPER_SAMPLE_RATE),
        "-c:a", "pcm_s16le", str(dst),
    ])


def encode_m4a(src: Path, dst: Path, bitrate: str = "256k") -> None:
    """WAV -> AAC in M4A fuer den Browser."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg([
        "-i", str(src), "-vn", "-c:a", "aac", "-b:a", bitrate,
        "-movflags", "+faststart", str(dst),
    ])


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Liest eine 16-Bit-WAV. Rueckgabe: float32-Array (Kanaele, Samples) in [-1, 1], Abtastrate."""
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2:
            raise FFmpegError(f"{path.name}: erwartet wird 16-Bit-PCM.")
        channels = wav.getnchannels()
        rate = wav.getframerate()
        frames = wav.readframes(wav.getnframes())
    data = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    return np.ascontiguousarray(data.reshape(-1, channels).T), rate


def write_wav(path: Path, data: np.ndarray, rate: int) -> None:
    """Schreibt ein float-Array (Kanaele, Samples) als 16-Bit-WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(data, dtype=np.float32), -1.0, 1.0)
    pcm = np.round(clipped.T * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(data.shape[0])
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm.tobytes())


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wav:
        return wav.getnframes() / float(wav.getframerate())
