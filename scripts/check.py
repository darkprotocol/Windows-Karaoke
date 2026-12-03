"""Pruefliste: laeuft jeder Modell-Schritt auf diesem Rechner, und worauf?

Aufruf:  start.bat check              (alle Pruefungen)
         start.bat check --skip-llm   (ohne das Sprachmodell)

Geprueft wird der Reihe nach, jeweils mit Zeitmessung:
  1. System: Grafikkarten, Arbeitsspeicher, ffmpeg
  2. PyTorch: CUDA verfuegbar (nur NVIDIA) oder CPU?
  3. Demucs auf dem Beispielsong (Geraet, Dauer)
  4. faster-whisper mit Wort-Zeitstempeln (Sprachprobe aus der Windows-Sprachausgabe)
  5. Qwen ueber llama.cpp: Grafikkarte oder CPU, striktes JSON, Dauer
"""

from __future__ import annotations

import argparse
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from karaoke.config import apply_cache_environment, load_settings  # noqa: E402

RESULTS: list[tuple[str, str, float, str]] = []


class SkipCheck(Exception):
    pass


def check(name: str):
    """Dekorator: fuehrt eine Pruefung aus, misst die Zeit und faengt Fehler ab."""
    def wrap(fn):
        def run(*args, **kwargs):
            print(f"\n=== {name} ===", flush=True)
            started = time.perf_counter()
            try:
                detail = fn(*args, **kwargs) or ""
                status = "OK"
            except SkipCheck as exc:
                detail, status = str(exc), "ÜBERSPRUNGEN"
            except Exception as exc:
                traceback.print_exc()
                detail, status = f"{type(exc).__name__}: {exc}", "FEHLER"
            seconds = time.perf_counter() - started
            print(f"--> {status} ({seconds:.1f} s) {detail}", flush=True)
            RESULTS.append((name, status, seconds, detail))
        return run
    return wrap


def powershell(command: str) -> str:
    result = subprocess.run(
        ["powershell", "-NoProfile", "-Command", command], capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    return result.stdout.strip()


@check("1. System")
def check_system(settings):
    print("System:      ", platform.platform(), "| Python", platform.python_version())
    if sys.platform == "win32":
        print("Prozessor:   ", powershell("(Get-CimInstance Win32_Processor).Name"))
        print("RAM:         ", powershell("'{0:N0} GB' -f ((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB)"))
        for line in powershell("(Get-CimInstance Win32_VideoController).Name").splitlines():
            print("Grafikkarte: ", line)
        # Der Treiber meldet hier hoechstens 4 GB; den echten Grafikspeicher nennt llama.cpp in Schritt 5.
    print(f"Frei im Projektordner: {shutil.disk_usage(ROOT).free / 1e9:.0f} GB")
    from karaoke.pipeline.ffmpeg import ffmpeg_exe

    exe = ffmpeg_exe()
    version = subprocess.run([exe, "-version"], capture_output=True, text=True).stdout.splitlines()[0]
    print("ffmpeg:      ", version)
    if not Path(exe).resolve().is_relative_to(ROOT):
        raise RuntimeError("ffmpeg liegt außerhalb des Projektordners.")
    return platform.platform()


@check("2. PyTorch")
def check_torch(settings):
    import torch

    cuda = torch.cuda.is_available()
    print("torch", torch.__version__, "| CUDA verfügbar:", cuda)
    if not cuda:
        return "CPU (CUDA gibt es nur mit NVIDIA-Karte und der CUDA-Fassung von PyTorch)"
    name = torch.cuda.get_device_name(0)
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    a = torch.rand(2000, 2000, device="cuda")
    started = time.perf_counter()
    (a @ a).sum().item()
    print(f"2000x2000-Matrixprodukt auf der Grafikkarte: {time.perf_counter() - started:.3f} s")
    return f"CUDA auf {name} ({total:.0f} GB)"


@check("3. Demucs (Stimmtrennung)")
def check_demucs(settings, work: Path):
    from karaoke.demo import RATE, demo_duration, render_demo_audio
    from karaoke.pipeline.ffmpeg import write_wav
    from karaoke.pipeline.separate import DemucsSeparator, pick_device

    vocals, backing = render_demo_audio()
    write_wav(work / "mix.wav", vocals + backing, RATE)
    wanted = pick_device(settings.demucs_device)
    print(f"Modell {settings.demucs_model}, gewünschtes Gerät: {wanted}, Audio: {demo_duration():.0f} s")
    started = time.perf_counter()
    info = DemucsSeparator(settings.demucs_model, settings.demucs_device).separate(
        work / "mix.wav", work / "vocals.wav", work / "instrumental.wav", lambda fraction: None
    )
    seconds = time.perf_counter() - started
    print(f"Genutztes Gerät: {info.device} | {seconds:.1f} s | {demo_duration() / seconds:.1f}x Echtzeit")
    if info.note:
        print("Hinweis:", info.note)
    return f"{info.device}, {seconds:.1f} s für {demo_duration():.0f} s Audio"


@check("4. faster-whisper (Wort-Zeitstempel)")
def check_whisper(settings, work: Path):
    if sys.platform != "win32":
        raise SkipCheck("Sprachprobe gibt es nur unter Windows")
    from karaoke.pipeline.ffmpeg import to_mono_16k
    from karaoke.pipeline.transcribe import FasterWhisperTranscriber

    spoken = work / "probe.wav"
    # Die Sprachausgabe gehoert zu Windows und liefert eine Sprachprobe ohne fremde Audiodatei.
    powershell(
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$s.SetOutputToWaveFile('{spoken}'); "
        "$s.Speak('The quick brown fox jumps over the lazy dog. This is a test of the karaoke program.'); "
        "$s.Dispose()"
    )
    if not spoken.is_file():
        raise RuntimeError("Die Windows-Sprachausgabe hat keine Datei erzeugt.")
    to_mono_16k(spoken, work / "probe16k.wav")
    local = settings.model_dir(settings.whisper_model)
    reference = str(local) if (local / "model.bin").is_file() else settings.whisper_model
    transcriber = FasterWhisperTranscriber(reference, settings.whisper_device, settings.whisper_compute)

    started = time.perf_counter()
    auto = transcriber.transcribe(work / "probe16k.wav", None)
    first = time.perf_counter() - started
    started = time.perf_counter()
    result = transcriber.transcribe(work / "probe16k.wav", "en")
    seconds = time.perf_counter() - started
    for word in result.words:
        print(f"  {word.start:6.2f} - {word.end:6.2f}  {word.text}")
    print(f"Automatische Sprache: {auto.language} | erster Lauf {first:.1f} s, zweiter {seconds:.1f} s | {result.note}")
    if len(result.words) < 10:
        raise RuntimeError(f"Nur {len(result.words)} Wörter mit Zeitstempel erkannt.")
    if any(b.start < a.start for a, b in zip(result.words, result.words[1:])):
        raise RuntimeError("Zeitstempel sind nicht aufsteigend.")
    return f"{len(result.words)} Wörter, Sprache auto={auto.language}, {seconds:.1f} s, {result.note}"


@check("5. Qwen über llama.cpp")
def check_llm(settings):
    from karaoke.jobs import _llm_factory
    from karaoke.llm_merge import build_messages, parse_response
    from karaoke.lyrics import Word

    heard = "the quick brown focks jumps over the lasy dog this is a tast of the karaoke program".split()
    words = [Word(text, 1.0 + i * 0.5, 1.4 + i * 0.5) for i, text in enumerate(heard)]
    messages = build_messages(words, 0, len(words), "en")
    log_file = settings.data_dir / "logs" / "llama-server.log"
    offset = log_file.stat().st_size if log_file.is_file() else 0

    print("Modell:", settings.llm_path)
    started = time.perf_counter()
    from karaoke.tools import list_devices, llama_server

    vulkan = llama_server("vulkan")
    for device in (list_devices(vulkan) if vulkan else []):
        kind = "integriert, wird nicht automatisch genutzt" if device["integrated"] else "dediziert"
        print(f"Vulkan-Gerät {device['id']}: {device['name']} ({device['total_mib']} MiB, {device['free_mib']} MiB frei, {kind})")
    with _llm_factory(settings)() as llm:
        load_seconds = time.perf_counter() - started
        backend = llm.backend
        print(f"Geladen in {load_seconds:.1f} s über llama.cpp ({backend}{': ' + llm.device_name if llm.device_name and backend != 'cpu' else ''})")
        started = time.perf_counter()
        raw = llm.complete(messages, 400)
        generate_seconds = time.perf_counter() - started
    print("Antwort des Modells:")
    print(raw)

    # Was llama.cpp selbst ueber Grafikkarte und Speicher meldet
    text = log_file.read_bytes()[offset:].decode("utf-8", errors="replace") if log_file.is_file() else ""
    layers = "CPU" if backend == "cpu" else "Grafikkarte"
    speed = re.findall(r"eval time =\s+[\d.]+ ms /\s+(\d+) tokens.*?([\d.]+) tokens per second", text)
    if speed:
        print(f"Erzeugung: {speed[-1][0]} Token mit {speed[-1][1]} Token pro Sekunde")

    corrections, breaks = parse_response(raw, 0, len(words))
    print("Korrekturen:", corrections, "| Zeilenumbrüche:", breaks)
    if "<think>" in raw:
        raise RuntimeError("Der Denkmodus ist nicht abgeschaltet.")
    return f"{backend}, {layers}, laden {load_seconds:.1f} s, erzeugen {generate_seconds:.1f} s, {len(corrections)} Korrekturen"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-llm", action="store_true", help="Sprachmodell nicht prüfen")
    parser.add_argument("--skip-demucs", action="store_true", help="Demucs nicht prüfen")
    args = parser.parse_args()

    settings = load_settings()
    apply_cache_environment(settings)
    (settings.data_dir / "tmp").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=settings.data_dir / "tmp") as tmp:
        work = Path(tmp)
        check_system(settings)
        check_torch(settings)
        if not args.skip_demucs:
            check_demucs(settings, work)
        check_whisper(settings, work)
        if not args.skip_llm and settings.llm_enabled:
            check_llm(settings)

    print("\n=== Zusammenfassung ===")
    for name, status, seconds, detail in RESULTS:
        print(f"{status:13} {seconds:7.1f} s  {name}: {detail}")
    return 1 if any(status == "FEHLER" for _, status, _, _ in RESULTS) else 0


if __name__ == "__main__":
    sys.exit(main())
