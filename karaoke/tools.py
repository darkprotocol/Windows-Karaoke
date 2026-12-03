"""Fertige Programme, die in den Projektordner geladen werden: llama.cpp fuer das Sprachmodell.

llama.cpp gibt es fuer Windows als fertig gebaute Programme. Geladen werden zwei Fassungen:

- "vulkan": rechnet ueber Vulkan auf der Grafikkarte, egal ob NVIDIA, AMD oder Intel
- "cpu":    Rueckfall fuer Rechner ohne (nutzbare) Grafikkarte

Version und Pruefsummen sind hier fest eingetragen, damit jeder dieselben, geprueften
Dateien bekommt. Geladen wird nur von der offiziellen Release-Seite des Projekts.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

from .config import ROOT

LLAMA_VERSION = "b12931"
LLAMA_URL = "https://github.com/ggml-org/llama.cpp/releases/download/{version}/{name}"
LLAMA_BUILDS: dict[str, tuple[str, str]] = {
    # Fassung: (Dateiname, SHA-256)
    "vulkan": ("llama-b12931-bin-win-vulkan-x64.zip",
               "49e61d5cad2794d40fcb405314adc423fe8e26d16ea29ca0de604fb397d0f727"),
    "cpu": ("llama-b12931-bin-win-cpu-x64.zip",
            "721df5b2148d5a9a18df313943395253a9120c9fa94ff31ecf46072d17a1678e"),
}
TOOLS_DIR = ROOT / ".tools"


def llama_dir(variant: str) -> Path:
    return TOOLS_DIR / "llama.cpp" / f"{LLAMA_VERSION}-{variant}"


def llama_server(variant: str) -> Path | None:
    """Pfad zu llama-server.exe dieser Fassung, falls sie schon entpackt ist."""
    folder = llama_dir(variant)
    if not folder.is_dir():
        return None
    for candidate in folder.rglob("llama-server.exe"):
        return candidate
    return None


# Integrierte Grafik (im Prozessor) teilt sich den Arbeitsspeicher und ist fuer ein
# Sprachmodell meist langsamer als die CPU-Fassung. Sie wird deshalb nicht automatisch gewaehlt.
_INTEGRATED = re.compile(
    r"intel|\buhd\b|iris|radeon\(tm\) graphics|radeon graphics|\bvega\b|microsoft basic|llvmpipe|swiftshader",
    re.IGNORECASE,
)
_DEVICE_LINE = re.compile(r"^\s*(Vulkan\d+):\s*(.+?)\s*\((\d+) MiB, (\d+) MiB free\)\s*$")


def parse_devices(output: str) -> list[dict]:
    """Liest die Ausgabe von `llama-server --list-devices`."""
    devices = []
    for line in output.splitlines():
        match = _DEVICE_LINE.match(line)
        if match:
            devices.append({
                "id": match.group(1), "name": match.group(2),
                "total_mib": int(match.group(3)), "free_mib": int(match.group(4)),
                "integrated": bool(_INTEGRATED.search(match.group(2))),
            })
    return devices


def list_devices(server: Path) -> list[dict]:
    """Grafikkarten, die llama.cpp ueber Vulkan sieht (leer, wenn keine oder bei einem Fehler)."""
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        result = subprocess.run(
            [str(server), "--list-devices"], capture_output=True, text=True, timeout=60,
            encoding="utf-8", errors="replace", cwd=str(server.parent), creationflags=flags,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_devices(result.stdout + "\n" + result.stderr)


def pick_device(devices: list[dict], wanted: str = "auto") -> dict | None:
    """Waehlt die Grafikkarte fuer das Sprachmodell.

    auto:        die dedizierte Karte mit dem meisten Speicher; integrierte Grafik zaehlt nicht
    Vulkan0 ...: genau dieses Geraet, auch wenn es integriert ist
    off:         keine
    """
    if wanted == "off":
        return None
    if wanted != "auto":
        return next((d for d in devices if d["id"].lower() == wanted.lower()), None)
    dedicated = [d for d in devices if not d["integrated"]]
    return max(dedicated, key=lambda d: d["total_mib"]) if dedicated else None


def download_llama(variant: str, show=print) -> Path:
    """Laedt und entpackt eine llama.cpp-Fassung, falls sie fehlt. Prueft die SHA-256-Summe."""
    existing = llama_server(variant)
    if existing is not None:
        return existing
    name, expected = LLAMA_BUILDS[variant]
    url = LLAMA_URL.format(version=LLAMA_VERSION, name=name)
    target = llama_dir(variant)
    archive = TOOLS_DIR / name
    TOOLS_DIR.mkdir(parents=True, exist_ok=True)
    show(f"  Lade {name} ...")
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as response, open(archive, "wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        last_shown = -1
        while chunk := response.read(1024 * 256):
            out.write(chunk)
            digest.update(chunk)
            done += len(chunk)
            percent = int(100 * done / total) if total else 0
            if percent // 10 != last_shown:
                last_shown = percent // 10
                show(f"    {done / 1e6:5.1f} MB ({percent} %)")
    if digest.hexdigest() != expected:
        archive.unlink(missing_ok=True)
        raise RuntimeError(
            f"Prüfsumme von {name} stimmt nicht (erwartet {expected}, erhalten {digest.hexdigest()})."
        )
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(target)
    archive.unlink(missing_ok=True)
    server = llama_server(variant)
    if server is None:
        raise RuntimeError(f"In {name} wurde kein llama-server.exe gefunden.")
    return server
