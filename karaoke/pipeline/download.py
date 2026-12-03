"""Schritt 0 (optional): Tonspur eines YouTube-Videos mit yt-dlp herunterladen.

Geladen wird nur die Tonspur im Originalformat (meist m4a oder webm/opus);
das Umwandeln uebernimmt danach der normale ffmpeg-Schritt. yt-dlp braucht
fuer YouTube eine JavaScript-Laufzeit; die kommt als Python-Paket "deno"
mit und liegt damit ebenfalls im Projektordner.

Bitte nur Inhalte laden, die man laden darf (eigene Videos, freie Lizenzen
oder mit Erlaubnis). Die Nutzungsbedingungen von YouTube und das Urheberrecht
gelten unabhaengig von dieser App.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from urllib.parse import urlsplit

from .interfaces import DownloadInfo, Progress

log = logging.getLogger(__name__)

ALLOWED_HOSTS = {
    "youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be",
}
URL_PLACEHOLDER_TITLE = "YouTube-Video"
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


class DownloadError(RuntimeError):
    pass


def validate_youtube_url(url: str) -> str:
    """Prueft, dass es ein http(s)-Link zu YouTube ist, und gibt ihn bereinigt zurueck."""
    cleaned = (url or "").strip()
    if not cleaned or len(cleaned) > 500 or any(ch.isspace() for ch in cleaned):
        raise ValueError("Bitte einen YouTube-Link einfügen.")
    parts = urlsplit(cleaned)
    if parts.scheme not in ("http", "https"):
        raise ValueError("Der Link muss mit https:// beginnen.")
    if (parts.hostname or "").lower() not in ALLOWED_HOSTS or parts.username or parts.password:
        raise ValueError("Es werden nur Links zu youtube.com oder youtu.be unterstützt.")
    if parts.port not in (None, 80, 443):
        raise ValueError("Es werden nur Links zu youtube.com oder youtu.be unterstützt.")
    if not (parts.path.strip("/") or parts.query):
        raise ValueError("Der Link zeigt auf kein bestimmtes Video.")
    return cleaned


def find_deno() -> str | None:
    """Pfad zur JavaScript-Laufzeit aus dem Python-Paket "deno" (falls installiert)."""
    try:
        import deno

        return str(deno.find_deno_bin())
    except Exception:
        return None


class YtDlpDownloader:
    def __init__(self, cache_dir: Path, max_minutes: int = 20, max_megabytes: int = 500):
        self.cache_dir = cache_dir
        self.max_seconds = max_minutes * 60
        self.max_bytes = max_megabytes * 1024 * 1024

    def download(self, url: str, target_dir: Path, progress: Progress) -> DownloadInfo:
        try:
            import yt_dlp
        except ImportError as exc:
            raise DownloadError("yt-dlp ist nicht installiert.") from exc

        target_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        def hook(status: dict) -> None:
            if status.get("status") == "downloading":
                total = status.get("total_bytes") or status.get("total_bytes_estimate")
                if total:
                    progress(min(1.0, (status.get("downloaded_bytes") or 0) / total))

        deno = find_deno()
        options = {
            # Stereo bevorzugen: manche Videos bieten als "beste" Tonspur Raumklang an.
            "format": "bestaudio[audio_channels<=2]/bestaudio/best",
            "outtmpl": str(target_dir / "source.%(ext)s"),
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "noprogress": True,
            "overwrites": True,
            "retries": 3,
            "socket_timeout": 30,
            "max_filesize": self.max_bytes,
            "fixup": "never",  # kein ffmpeg noetig, das Umwandeln macht der naechste Schritt
            "cachedir": str(self.cache_dir),
            "progress_hooks": [hook],
            "js_runtimes": {"deno": {"path": deno} if deno else {}},
        }
        try:
            with yt_dlp.YoutubeDL(options) as ydl:
                info = ydl.extract_info(url, download=False)
                if info.get("_type") == "playlist" or "entries" in info:
                    raise DownloadError("Der Link zeigt auf eine Playlist. Bitte ein einzelnes Video verlinken.")
                if info.get("is_live"):
                    raise DownloadError("Laufende Livestreams können nicht geladen werden.")
                duration = info.get("duration")
                if duration and duration > self.max_seconds:
                    raise DownloadError(
                        f"Das Video ist {duration / 60:.0f} Minuten lang. "
                        f"Erlaubt sind höchstens {self.max_seconds // 60} Minuten."
                    )
                info = ydl.process_ie_result(info, download=True)
                path = Path(ydl.prepare_filename(info))
        except DownloadError:
            raise
        except Exception as exc:  # yt_dlp.utils.DownloadError und Netzwerkfehler
            message = _ANSI.sub("", str(exc)).replace("ERROR: ", "").strip()
            raise DownloadError(f"Download fehlgeschlagen: {message[:300]}") from exc

        if not path.is_file():
            candidates = sorted(target_dir.glob("source.*"))
            if not candidates:
                raise DownloadError("Download fehlgeschlagen: Es wurde keine Datei gespeichert.")
            path = candidates[0]
        return DownloadInfo(
            path=path,
            title=str(info.get("track") or info.get("title") or "").strip(),
            artist=str(info.get("artist") or info.get("creator") or info.get("uploader") or "").strip(),
            duration=float(duration) if duration else None,
        )
