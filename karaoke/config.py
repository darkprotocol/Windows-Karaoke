"""Einstellungen aus Umgebungsvariablen bzw. der Datei .env im Projektordner.

Alle Pfade liegen bewusst innerhalb des Projektordners, damit "Ordner loeschen"
wirklich alles entfernt.
"""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Qwen als GGUF-Datei fuer llama.cpp. Q4_K_M (5,7 GB) passt mit Kontext in 8 GB Grafikspeicher.
DEFAULT_LLM_MODEL = "unsloth/Qwen3.5-9B-GGUF"
DEFAULT_LLM_FILE = "Qwen3.5-9B-Q4_K_M.gguf"
DEFAULT_WHISPER_MODEL = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
DEFAULT_DEMUCS_MODEL = "htdemucs_ft"

ALLOWED_EXTENSIONS = (".mp3", ".wav", ".flac", ".m4a")


def read_env_file(path: Path) -> dict[str, str]:
    """Liest eine einfache KEY=WERT-Datei. Kommentare (#) und Leerzeilen werden ignoriert."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        else:
            # Kommentar am Zeilenende abschneiden ("WERT  # Hinweis")
            value = value.split(" #", 1)[0].strip()
        values[key] = value
    return values


def _as_bool(value: str) -> bool:
    return value.strip().lower() in ("1", "true", "yes", "on", "ja")


def _resolve(path_value: str) -> Path:
    path = Path(path_value).expanduser()
    return path if path.is_absolute() else (ROOT / path).resolve()


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    data_dir: Path
    models_dir: Path
    llm_model: str       # Hugging-Face-Repository mit GGUF-Dateien
    llm_file: str        # GGUF-Datei darin
    llm_enabled: bool
    llm_gpu: str         # auto | off   (auto = Grafikkarte ueber Vulkan, sonst CPU)
    llm_context: int
    whisper_model: str
    whisper_device: str  # cpu | cuda | auto
    whisper_compute: str
    demucs_model: str
    demucs_device: str   # auto | cuda | cpu
    max_upload_mb: int
    max_download_minutes: int
    lyrics_lookup: bool
    demo_song: bool
    fake_pipeline: bool

    @property
    def songs_dir(self) -> Path:
        return self.data_dir / "songs"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "karaoke.sqlite3"

    @property
    def platform_name(self) -> str:
        return f"{platform.system()} {platform.machine()}"

    @property
    def llm_path(self) -> Path:
        """Lokaler Pfad der GGUF-Datei."""
        return self.model_dir(self.llm_model) / self.llm_file

    def model_dir(self, repo_id: str) -> Path:
        """Lokaler Ordner fuer ein Hugging-Face-Modell, z. B. models/unsloth__Qwen3.5-9B-GGUF"""
        return self.models_dir / repo_id.replace("/", "__")


def load_settings(env: dict[str, str] | None = None, env_file: Path | None = None) -> Settings:
    """Echte Umgebungsvariablen haben Vorrang vor .env; leere Werte gelten als nicht gesetzt."""
    merged = read_env_file(env_file if env_file is not None else ROOT / ".env")
    overrides = os.environ if env is None else env
    merged.update({key: value for key, value in overrides.items() if value.strip()})

    def get(key: str, default: str) -> str:
        value = merged.get(key, "")
        return value if value.strip() else default

    return Settings(
        host=get("HOST", "127.0.0.1"),
        port=int(get("PORT", "8080")),
        data_dir=_resolve(get("DATA_DIR", "data")),
        models_dir=_resolve(get("MODELS_DIR", "models")),
        llm_model=get("LLM_MODEL", DEFAULT_LLM_MODEL),
        llm_file=get("LLM_FILE", DEFAULT_LLM_FILE),
        llm_enabled=_as_bool(get("LLM_ENABLED", "1")),
        llm_gpu=get("LLM_GPU", "auto").lower(),
        llm_context=int(get("LLM_CONTEXT", "8192")),
        whisper_model=get("WHISPER_MODEL", DEFAULT_WHISPER_MODEL),
        whisper_device=get("WHISPER_DEVICE", "cpu").lower(),
        whisper_compute=get("WHISPER_COMPUTE", "int8").lower(),
        demucs_model=get("DEMUCS_MODEL", DEFAULT_DEMUCS_MODEL),
        demucs_device=get("DEMUCS_DEVICE", "auto").lower(),
        max_upload_mb=int(get("MAX_UPLOAD_MB", "500")),
        max_download_minutes=int(get("MAX_DOWNLOAD_MINUTES", "20")),
        lyrics_lookup=_as_bool(get("LYRICS_LOOKUP", "1")),
        demo_song=_as_bool(get("DEMO_SONG", "1")),
        fake_pipeline=_as_bool(get("KARAOKE_FAKE_PIPELINE", "0")),
    )


def apply_cache_environment(settings: Settings) -> None:
    """Lenkt alle Modell-Caches in den Projektordner um.

    Muss laufen, bevor torch oder huggingface_hub importiert werden. start.bat
    setzt dieselben Variablen; hier noch einmal, falls die App direkt mit
    "python -m karaoke" gestartet wird.
    """
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    defaults = {
        "HF_HOME": str(settings.models_dir / "hf-cache"),
        "TORCH_HOME": str(settings.models_dir / "torch"),
        "XDG_CACHE_HOME": str(ROOT / ".tools" / "cache"),
        # Zwischenspeicher der JavaScript-Laufzeit, die yt-dlp fuer YouTube braucht
        "DENO_DIR": str(ROOT / ".tools" / "cache" / "deno"),
        "DENO_NO_UPDATE_CHECK": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        # Windows kann ohne Entwicklermodus keine Symlinks anlegen; die Warnung dazu ist hier belanglos.
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, value)
