"""Die Windows-Schritte (faster-whisper, llama.cpp) mit nachgebauten Gegenstuecken.

Das prueft nicht die echten Modelle, sondern dass unsere Huellen die Bibliotheken und
Programme so aufrufen wie beabsichtigt. Die echte Pruefung macht `start.bat check`.
"""

from __future__ import annotations

import hashlib
import importlib
import io
import json
import pkgutil
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest

import karaoke
from karaoke import tools
from karaoke.jobs import keep_awake
from karaoke.llm_merge import RESPONSE_SCHEMA, correct_and_split
from karaoke.pipeline.ffmpeg import write_wav
from karaoke.pipeline.llm import LlamaServerLLM
from karaoke.setup_models import all_ready, required_models

from .conftest import evenly

FAKE_SERVER = str(Path(__file__).with_name("fake_llama_server.py"))


def test_every_module_imports():
    names = [m.name for m in pkgutil.walk_packages(karaoke.__path__, "karaoke.")]
    assert "karaoke.pipeline.llm" in names and "karaoke.pipeline.transcribe" in names
    for name in names:
        if name != "karaoke.__main__":
            importlib.import_module(name)


def test_keep_awake_does_not_fail():
    with keep_awake():
        pass


# ---------------------------------------------------------------- Whisper

def sung(seconds: float, *spans: tuple[float, float]) -> np.ndarray:
    """Mono-Testspur mit 16 kHz: Ton in den angegebenen Abschnitten, sonst Stille."""
    t = np.arange(int(seconds * 16000)) / 16000
    mask = np.zeros_like(t, dtype=bool)
    for start, end in spans:
        mask |= (t >= start) & (t < end)
    return (0.3 * np.sin(2 * np.pi * 220 * t) * mask).astype(np.float32)[None, :]


class FakeWord:
    def __init__(self, word, start, end):
        self.word, self.start, self.end = word, start, end


class FakeSegment:
    def __init__(self, words):
        self.words = words


@pytest.fixture
def fake_faster_whisper(monkeypatch):
    state = {"models": [], "calls": [], "cuda_works": False,
             "answers": {"first": [(" Bruder", 0.5, 0.9), (" Jakob", 1.0, 1.6)], "second": []}}

    class WhisperModel:
        def __init__(self, path, device="cpu", compute_type="default", cpu_threads=0):
            if device == "cuda" and not state["cuda_works"]:
                raise RuntimeError("Library cublas64_12.dll is not found")
            state["models"].append({"path": path, "device": device, "compute_type": compute_type, "cpu_threads": cpu_threads})

        def transcribe(self, audio, **kwargs):
            state["calls"].append({"samples": len(audio), "dtype": str(audio.dtype), **kwargs})
            info = types.SimpleNamespace(language=kwargs.get("language") or "de")
            if not kwargs.get("word_timestamps"):
                return iter([]), info
            key = "second" if kwargs.get("hallucination_silence_threshold") else "first"
            return iter([FakeSegment([FakeWord(*w) for w in state["answers"][key]])]), info

    module = types.ModuleType("faster_whisper")
    module.WhisperModel = WhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    return state


def test_whisper_detects_language_then_asks_for_word_timestamps(tmp_path, fake_faster_whisper):
    from karaoke.pipeline.transcribe import FasterWhisperTranscriber

    state = fake_faster_whisper
    write_wav(tmp_path / "v.wav", sung(40, (0.4, 2.0)), 16000)
    result = FasterWhisperTranscriber("models/whisper").transcribe(tmp_path / "v.wav", None)

    assert state["models"] == [{"path": "models/whisper", "device": "cpu", "compute_type": "int8",
                                "cpu_threads": state["models"][0]["cpu_threads"]}]
    assert state["models"][0]["cpu_threads"] >= 1
    calls = state["calls"]
    assert [c.get("word_timestamps", False) for c in calls] == [False, True]
    assert calls[0]["samples"] == 16000 * 30                        # Sprache aus einem 30-s-Ausschnitt
    assert calls[1]["samples"] == 16000 * 40 and calls[1]["language"] == "de"
    assert calls[1]["clip_timestamps"] == pytest.approx([0.1, 2.3], abs=0.05)   # nur der gesungene Abschnitt
    assert all(c["condition_on_previous_text"] is False and c["vad_filter"] is False for c in calls)
    assert result.language == "de" and result.note == "CPU"
    assert [(w.text, w.start, w.end) for w in result.words] == [("Bruder", 0.5, 0.9), ("Jakob", 1.0, 1.6)]


def test_whisper_with_fixed_language_runs_once_and_skips_silent_tracks(tmp_path, fake_faster_whisper):
    from karaoke.pipeline.transcribe import FasterWhisperTranscriber

    state = fake_faster_whisper
    write_wav(tmp_path / "v.wav", sung(5, (0.4, 2.0)), 16000)
    result = FasterWhisperTranscriber("m").transcribe(tmp_path / "v.wav", "en")
    assert len(state["calls"]) == 1 and state["calls"][0]["language"] == "en" and result.language == "en"

    state["calls"].clear()
    state["models"].clear()
    write_wav(tmp_path / "still.wav", np.zeros((1, 16000 * 5), dtype=np.float32), 16000)
    silent = FasterWhisperTranscriber("m").transcribe(tmp_path / "still.wav", "en")
    assert silent.words == [] and "kein Gesang" in silent.note
    assert state["calls"] == [] and state["models"] == []            # Modell gar nicht erst geladen


def test_whisper_retries_when_much_singing_has_no_words(tmp_path, fake_faster_whisper):
    from karaoke.pipeline.transcribe import FasterWhisperTranscriber

    state = fake_faster_whisper
    state["answers"] = {"first": [(" a", 1.0, 1.5)],
                        "second": [(" a", 1.0, 1.5), (" b", 3.0, 3.5), (" c", 5.0, 5.5), (" d", 7.0, 7.5)]}
    write_wav(tmp_path / "v.wav", sung(10, (0.8, 8.0)), 16000)
    result = FasterWhisperTranscriber("m").transcribe(tmp_path / "v.wav", "en")
    assert len(state["calls"]) == 2 and state["calls"][1]["hallucination_silence_threshold"] == 2.0
    assert len(result.words) == 4 and "zweiter Durchlauf gewählt" in result.note

    state["calls"].clear()
    state["answers"]["second"] = []
    result = FasterWhisperTranscriber("m").transcribe(tmp_path / "v.wav", "en")
    assert len(result.words) == 1 and "keine Verbesserung" in result.note


def test_whisper_falls_back_to_cpu_when_the_gpu_libraries_are_missing(tmp_path, fake_faster_whisper):
    from karaoke.pipeline.transcribe import FasterWhisperTranscriber

    state = fake_faster_whisper
    write_wav(tmp_path / "v.wav", sung(5, (0.4, 2.0)), 16000)
    result = FasterWhisperTranscriber("m", device="cuda").transcribe(tmp_path / "v.wav", "en")
    assert [m["device"] for m in state["models"]] == ["cpu"] and result.note == "CPU"

    state["models"].clear()
    state["cuda_works"] = True
    result = FasterWhisperTranscriber("m", device="cuda").transcribe(tmp_path / "v.wav", "en")
    assert [(m["device"], m["compute_type"]) for m in state["models"]] == [("cuda", "float16")]
    assert result.note == "Grafikkarte"


def test_whisper_rejects_wrong_sample_rate(tmp_path, fake_faster_whisper):
    from karaoke.pipeline.transcribe import FasterWhisperTranscriber

    write_wav(tmp_path / "v.wav", np.zeros((1, 44100), dtype=np.float32), 44100)
    with pytest.raises(RuntimeError, match="16000"):
        FasterWhisperTranscriber("m").transcribe(tmp_path / "v.wav", "en")


# ------------------------------------------------------------- llama.cpp

def records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


@pytest.fixture
def model_file(tmp_path) -> Path:
    path = tmp_path / "modell.gguf"
    path.write_bytes(b"GGUF")
    return path


def launcher(record: Path, *extra: str) -> list[str]:
    return [sys.executable, FAKE_SERVER, "--record", str(record), *extra]


def test_llm_starts_the_server_asks_it_and_stops_it(tmp_path, model_file):
    record = tmp_path / "gpu.jsonl"
    llm = LlamaServerLLM(model_file, [("vulkan", launcher(record))], context=4096, log_file=tmp_path / "log" / "llama.log")
    with pytest.raises(RuntimeError, match="nicht geladen"):
        llm.complete([], 10)
    with llm as running:
        process = running._process
        assert running.backend == "vulkan" and process.poll() is None
        reply = running.complete([{"role": "user", "content": "hi"}], 123)
    assert json.loads(reply) == {"corrections": [], "line_breaks": [0]}
    assert process.poll() is not None                                  # Prozess beendet, Speicher frei
    assert (tmp_path / "log" / "llama.log").is_file()

    started, asked = records(record)
    arguments = started["args"]
    assert arguments[arguments.index("-m") + 1] == str(model_file)
    assert arguments[arguments.index("--host") + 1] == "127.0.0.1"    # nur auf diesem Rechner erreichbar
    assert arguments[arguments.index("-c") + 1] == "4096"
    assert arguments[arguments.index("--reasoning-budget") + 1] == "0"
    assert "-ngl" not in arguments                                     # llama.cpp passt die GPU-Schichten selbst an
    request = asked["request"]
    assert request["messages"] == [{"role": "user", "content": "hi"}] and request["max_tokens"] == 123
    assert request["temperature"] == 0
    assert request["chat_template_kwargs"] == {"enable_thinking": False}
    assert request["response_format"]["json_schema"]["schema"] == RESPONSE_SCHEMA


def test_llm_falls_back_to_the_cpu_build_when_the_gpu_build_does_not_start(tmp_path, model_file):
    gpu, cpu = tmp_path / "gpu.jsonl", tmp_path / "cpu.jsonl"
    servers = [("vulkan", launcher(gpu, "--fail")), ("cpu", launcher(cpu))]
    with LlamaServerLLM(model_file, servers) as llm:
        assert llm.backend == "cpu"
        llm.complete([{"role": "user", "content": "hi"}], 10)
    assert len(records(gpu)) == 1                                      # gestartet, sofort beendet
    cpu_args = records(cpu)[0]["args"]
    assert cpu_args[cpu_args.index("-ngl") + 1] == "0"                 # CPU-Fassung ohne Grafikkarte


def test_llm_reports_clearly_when_nothing_works(tmp_path, model_file):
    with pytest.raises(RuntimeError, match="weder auf der Grafikkarte noch auf der CPU"):
        with LlamaServerLLM(model_file, [("vulkan", launcher(tmp_path / "a", "--fail")), ("cpu", launcher(tmp_path / "b", "--fail"))]):
            pass
    with pytest.raises(RuntimeError, match="Sprachmodell fehlt"):
        with LlamaServerLLM(tmp_path / "fehlt.gguf", [("cpu", launcher(tmp_path / "c"))]):
            pass
    with pytest.raises(RuntimeError, match="nicht eingerichtet"):
        with LlamaServerLLM(model_file, []):
            pass


def test_llm_answer_flows_through_the_merge(tmp_path, model_file):
    words = evenly("hello darkness my old friend")
    with LlamaServerLLM(model_file, [("cpu", launcher(tmp_path / "r.jsonl"))]) as llm:
        result = correct_and_split(words, llm, "en")
    assert result.stats.chunks_failed == 0
    assert [(w.start, w.end) for line in result.lines for w in line] == [(w.start, w.end) for w in words]


# ------------------------------------------------- Download von llama.cpp

def make_zip() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        bundle.writestr("llama-server.exe", b"MZ fake")
        bundle.writestr("vulkan-shaders.dll", b"x")
    return buffer.getvalue()


def test_llama_download_verifies_the_checksum(tmp_path, monkeypatch):
    payload = make_zip()
    monkeypatch.setattr(tools, "TOOLS_DIR", tmp_path)

    class Response(io.BytesIO):
        headers = {"Content-Length": str(len(payload))}

    requested = []
    monkeypatch.setattr(tools.urllib.request, "urlopen", lambda url, timeout: (requested.append(url), Response(payload))[1])

    # falsche Pruefsumme: nichts wird entpackt
    monkeypatch.setitem(tools.LLAMA_BUILDS, "vulkan", ("llama-test.zip", "0" * 64))
    with pytest.raises(RuntimeError, match="Prüfsumme"):
        tools.download_llama("vulkan", show=lambda *_: None)
    assert tools.llama_server("vulkan") is None and not list(tmp_path.glob("*.zip"))

    # richtige Pruefsumme: entpackt und danach nicht noch einmal geladen
    monkeypatch.setitem(tools.LLAMA_BUILDS, "vulkan", ("llama-test.zip", hashlib.sha256(payload).hexdigest()))
    server = tools.download_llama("vulkan", show=lambda *_: None)
    assert server.name == "llama-server.exe" and server.read_bytes() == b"MZ fake"
    assert requested[-1].endswith(f"/{tools.LLAMA_VERSION}/llama-test.zip")
    assert requested[-1].startswith("https://github.com/ggml-org/llama.cpp/releases/download/")
    count = len(requested)
    assert tools.download_llama("vulkan", show=lambda *_: None) == server and len(requested) == count


def test_required_models(settings):
    names = dict(required_models(settings))
    assert names == {
        "demucs": "htdemucs_ft",
        "whisper": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        "llm": "unsloth/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf",
    }
    assert all_ready(settings) is False


# ----------------------------------------------- Auswahl der Grafikkarte

DEVICE_OUTPUT = """Available devices:
  Vulkan0: AMD Radeon RX 7900 XTX (24560 MiB, 23748 MiB free)
  Vulkan1: AMD Radeon(TM) Graphics (48539 MiB, 46112 MiB free)
"""


def test_devices_are_parsed_and_the_dedicated_card_is_chosen():
    devices = tools.parse_devices(DEVICE_OUTPUT)
    assert [(d["id"], d["name"], d["total_mib"], d["free_mib"], d["integrated"]) for d in devices] == [
        ("Vulkan0", "AMD Radeon RX 7900 XTX", 24560, 23748, False),
        ("Vulkan1", "AMD Radeon(TM) Graphics", 48539, 46112, True),
    ]
    # die integrierte Grafik meldet mehr (geteilten) Speicher, wird aber nicht automatisch gewaehlt
    assert tools.pick_device(devices)["id"] == "Vulkan0"
    assert tools.pick_device(devices, "vulkan1")["id"] == "Vulkan1"   # ausdruecklich gewuenscht
    assert tools.pick_device(devices, "off") is None
    assert tools.pick_device(devices, "Vulkan7") is None


@pytest.mark.parametrize("output, expected", [
    ("Available devices:\n  Vulkan0: NVIDIA GeForce RTX 4060 (8188 MiB, 7300 MiB free)\n  Vulkan1: Intel(R) UHD Graphics 770 (16200 MiB, 15000 MiB free)\n", "Vulkan0"),
    ("Available devices:\n  Vulkan0: Intel(R) Iris(R) Xe Graphics (7900 MiB, 7000 MiB free)\n", None),   # nur integriert: CPU
    ("Available devices:\n", None),                                                                       # keine Grafikkarte
    ("error: vulkan-1.dll not found", None),
    ("Available devices:\n  Vulkan0: AMD Radeon RX 6600 (8176 MiB, 7900 MiB free)\n  Vulkan1: NVIDIA GeForce RTX 3090 (24576 MiB, 24000 MiB free)\n", "Vulkan1"),
])
def test_device_choice_for_typical_machines(output, expected):
    chosen = tools.pick_device(tools.parse_devices(output))
    assert (chosen["id"] if chosen else None) == expected
