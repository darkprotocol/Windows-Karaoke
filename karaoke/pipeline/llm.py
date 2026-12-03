"""Schritt 4: Qwen ueber llama.cpp.

Fuer Windows gibt es llama.cpp als fertiges Programm, aber nicht als fertiges Python-Paket.
Deshalb startet dieser Schritt `llama-server.exe` als Kindprozess, nur fuer die Dauer des
Schritts und nur auf 127.0.0.1 an einem freien Port. Beim Verlassen wird der Prozess
beendet; damit ist auch der Grafikspeicher sicher wieder frei.

Reihenfolge der Versuche: erst die Vulkan-Fassung (Grafikkarte von NVIDIA, AMD oder Intel),
dann die CPU-Fassung. Startet die erste nicht, etwa weil es keine nutzbare Grafikkarte
gibt, uebernimmt die zweite.
"""

from __future__ import annotations

import json
import logging
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from ..llm_merge import RESPONSE_SCHEMA

log = logging.getLogger(__name__)

START_TIMEOUT_SECONDS = 300
REQUEST_TIMEOUT_SECONDS = 600


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class LlamaServerLLM:
    """Kontextmanager: startet llama-server beim Eintritt und beendet ihn beim Verlassen."""

    def __init__(
        self,
        model_path: Path,
        servers: list[tuple[str, list[str]]],
        context: int = 8192,
        log_file: Path | None = None,
        extra_args: list[str] | None = None,
    ):
        # servers: Liste aus (Bezeichnung, Aufruf von llama-server als Argumentliste), bevorzugte zuerst
        self.model_path = Path(model_path)
        self.servers = servers
        self.context = context
        self.log_file = log_file
        self.extra_args = extra_args or []
        self.backend = ""          # welche Fassung tatsaechlich laeuft, z. B. "vulkan"
        self.device_name = ""      # Name der Grafikkarte, falls bekannt (setzt der Aufrufer)
        self._process: subprocess.Popen | None = None
        self._port = 0
        self._log_handle = None

    # ----------------------------------------------------------------- Start

    def _command(self, launcher: list[str], label: str) -> list[str]:
        command = [
            *launcher,
            "-m", str(self.model_path),
            "--host", "127.0.0.1",
            "--port", str(self._port),
            "-c", str(self.context),
            "-np", "1",                    # ein Song gleichzeitig, also ein Platz
            "--no-webui",
            "--reasoning-budget", "0",     # Denkmodus aus
        ]
        if label == "cpu":
            command += ["-ngl", "0"]
        # Ohne Angabe passt llama.cpp die Zahl der Schichten auf der Grafikkarte selbst an den
        # freien Grafikspeicher an. Was nicht passt, rechnet auf der CPU weiter.
        return command + self.extra_args

    def _healthy(self) -> bool:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self._port}/health", timeout=2) as response:
                return response.status == 200
        except (urllib.error.URLError, OSError, TimeoutError):
            return False

    def _start(self, label: str, launcher: list[str]) -> bool:
        self._port = _free_port()
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        if self.log_file is not None:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            self._log_handle = open(self.log_file, "ab")
            self._log_handle.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} Start ({label}) ===\n".encode())
            self._log_handle.flush()
        output = self._log_handle or subprocess.DEVNULL
        try:
            self._process = subprocess.Popen(
                self._command(launcher, label), stdout=output, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, cwd=str(Path(launcher[0]).parent), creationflags=flags,
            )
        except OSError as exc:
            log.warning("llama-server (%s) ließ sich nicht starten: %s", label, exc)
            self._close_log()
            return False
        deadline = time.monotonic() + START_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                log.warning("llama-server (%s) hat sich beim Laden beendet (Code %s).", label, self._process.returncode)
                self._process = None
                self._close_log()
                return False
            if self._healthy():
                self.backend = label
                return True
            time.sleep(0.5)
        log.warning("llama-server (%s) wurde nicht rechtzeitig bereit.", label)
        self._stop()
        return False

    def __enter__(self) -> "LlamaServerLLM":
        if not self.model_path.is_file():
            raise RuntimeError(f"Das Sprachmodell fehlt: {self.model_path}. start.bat lädt es.")
        if not self.servers:
            raise RuntimeError("llama.cpp ist nicht eingerichtet. start.bat lädt es.")
        for label, launcher in self.servers:
            log.info("Starte Sprachmodell über llama.cpp (%s)", label)
            if self._start(label, launcher):
                return self
        raise RuntimeError("Das Sprachmodell ließ sich weder auf der Grafikkarte noch auf der CPU starten.")

    # ----------------------------------------------------------------- Ende

    def _close_log(self) -> None:
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None

    def _stop(self) -> None:
        process, self._process = self._process, None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
        self._close_log()

    def __exit__(self, *exc_info) -> None:
        self._stop()

    # -------------------------------------------------------------- Anfrage

    def complete(self, messages: list[dict[str, str]], max_tokens: int) -> str:
        if self._process is None:
            raise RuntimeError("Das LLM ist nicht geladen (nur innerhalb von 'with' benutzen).")
        body = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0,             # deterministisch
            "cache_prompt": False,
            # Die Antwort wird schon beim Erzeugen auf dieses JSON-Schema eingeschraenkt.
            "response_format": {"type": "json_schema", "json_schema": {"name": "lyrics", "schema": RESPONSE_SCHEMA}},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        request = urllib.request.Request(
            f"http://127.0.0.1:{self._port}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            data = json.loads(response.read().decode("utf-8"))
        return data["choices"][0]["message"].get("content") or ""
