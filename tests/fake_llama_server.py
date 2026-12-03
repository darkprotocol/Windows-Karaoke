"""Nachgebauter llama-server fuer die Tests: versteht dieselben Argumente und Adressen.

Aufruf wie das Original:  ... -m MODELL --host 127.0.0.1 --port PORT ...
Zusatz fuer Tests:        --fail      beendet sich sofort (wie ein Start ohne nutzbare Grafikkarte)
                          --record F  schreibt Argumente und Anfragen als JSON-Zeilen nach F
"""

import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

args = sys.argv[1:]
record = args[args.index("--record") + 1] if "--record" in args else None


def note(entry):
    if record:
        with open(record, "a", encoding="utf-8") as out:
            out.write(json.dumps(entry) + "\n")


note({"args": args})
if "--fail" in args:
    sys.exit(3)
port = int(args[args.index("--port") + 1])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def _send(self, payload):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send({"status": "ok"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        note({"request": body})
        self._send({"choices": [{"message": {"content": '{"corrections": [], "line_breaks": [0]}'}}]})


HTTPServer(("127.0.0.1", port), Handler).serve_forever()
