"""Laedt beim ersten Start alle Modelle nach ./models und llama.cpp nach ./.tools.

Aufruf:  python -m karaoke.setup_models

Jedes fertig geladene Modell bekommt eine Markierungsdatei. Sind alle da,
startet die App im Offline-Modus und spricht nicht mehr mit Hugging Face.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from .config import Settings, apply_cache_environment, load_settings


def _marker(settings: Settings, kind: str, name: str) -> Path:
    safe = name.replace("/", "__")
    return settings.models_dir / f".{kind}-{safe}.complete"


def required_models(settings: Settings) -> list[tuple[str, str]]:
    """Liste aus (Art, Name)."""
    models = [("demucs", settings.demucs_model), ("whisper", settings.whisper_model)]
    if settings.llm_enabled:
        models.append(("llm", f"{settings.llm_model}/{settings.llm_file}"))
    return models


def all_ready(settings: Settings) -> bool:
    return all(_marker(settings, kind, name).is_file() for kind, name in required_models(settings))


def _gb(size: float) -> str:
    return f"{size / 1e9:.1f} GB"


def _check_space(settings: Settings, needed: float, label: str) -> None:
    free = shutil.disk_usage(settings.models_dir).free
    print(f"  Größe: {_gb(needed)}, frei auf dem Datenträger: {_gb(free)}")
    if needed > free - 2e9:
        raise SystemExit(f"  Zu wenig freier Speicherplatz für {label}.")


def _download_whisper(settings: Settings) -> None:
    from huggingface_hub import HfApi, snapshot_download

    repo = settings.whisper_model
    target = settings.model_dir(repo)
    try:
        info = HfApi().model_info(repo, files_metadata=True)
        present = sum(f.stat().st_size for f in target.rglob("*") if f.is_file()) if target.exists() else 0
        _check_space(settings, sum((s.size or 0) for s in info.siblings or []) - present, repo)
    except SystemExit:
        raise
    except Exception as exc:  # Groessenabfrage ist nur ein Komfort
        print(f"  (Größe konnte nicht ermittelt werden: {exc})")
    snapshot_download(repo_id=repo, local_dir=str(target))


def _download_llm(settings: Settings) -> None:
    from huggingface_hub import HfApi, hf_hub_download

    target = settings.model_dir(settings.llm_model)
    try:
        info = HfApi().model_info(settings.llm_model, files_metadata=True)
        size = next((s.size or 0) for s in info.siblings or [] if s.rfilename == settings.llm_file)
        if not settings.llm_path.is_file():
            _check_space(settings, size, settings.llm_file)
    except StopIteration:
        raise SystemExit(f"  Die Datei {settings.llm_file} gibt es in {settings.llm_model} nicht.") from None
    except SystemExit:
        raise
    except Exception as exc:
        print(f"  (Größe konnte nicht ermittelt werden: {exc})")
    hf_hub_download(repo_id=settings.llm_model, filename=settings.llm_file, local_dir=str(target))


def _download_demucs(name: str) -> None:
    from demucs.pretrained import get_model

    get_model(name)  # laedt die Gewichte in den Hugging-Face-Cache unter ./models


def _setup_llama(settings: Settings) -> bool:
    """llama.cpp-Programme laden (Vulkan und CPU). Rueckgabe: alles vorhanden?"""
    from .tools import LLAMA_VERSION, download_llama, llama_server

    wanted = ["cpu"] if settings.llm_gpu == "off" else ["vulkan", "cpu"]
    missing = [variant for variant in wanted if llama_server(variant) is None]
    if not missing:
        return True
    print(f"\nllama.cpp {LLAMA_VERSION} für das Sprachmodell")
    for variant in missing:
        try:
            download_llama(variant)
        except Exception as exc:
            print(f"  Download von llama.cpp ({variant}) fehlgeschlagen: {exc}")
            return False
    return True


def main() -> int:
    settings = load_settings()
    apply_cache_environment(settings)
    # Fuer den Download muss der Offline-Modus aus sein.
    os.environ.pop("HF_HUB_OFFLINE", None)

    if settings.llm_enabled and not _setup_llama(settings):
        print("Ohne llama.cpp läuft die App trotzdem; der Text bleibt dann unkorrigiert.")

    todo = [(kind, name) for kind, name in required_models(settings)
            if not _marker(settings, kind, name).is_file()]
    if not todo:
        print("Alle Modelle sind vorhanden.")
        return 0

    labels = {"demucs": "Stimmtrennung (Demucs)", "whisper": "Texterkennung (Whisper)", "llm": "Sprachmodell (Qwen)"}
    for number, (kind, name) in enumerate(todo, start=1):
        print(f"\n[{number}/{len(todo)}] {labels[kind]}: {name}")
        try:
            if kind == "demucs":
                _download_demucs(name)
            elif kind == "whisper":
                _download_whisper(settings)
            else:
                _download_llm(settings)
        except KeyboardInterrupt:
            print("\nAbgebrochen. Beim nächsten Start wird der Download fortgesetzt.")
            return 130
        except SystemExit as exc:
            print(exc)
            return 1
        except Exception as exc:
            print(f"\nDownload von {name} fehlgeschlagen: {exc}")
            if kind == "llm":
                print("Ohne Sprachmodell läuft die App trotzdem (LLM_ENABLED=0 in .env), "
                      "der Text bleibt dann unkorrigiert.")
            return 1
        _marker(settings, kind, name).write_text("ok\n", encoding="utf-8")
    print("\nAlle Modelle sind geladen.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
