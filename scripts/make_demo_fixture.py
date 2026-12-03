"""Schreibt fixtures/demo_song/lyrics.json neu aus der Notenliste in karaoke/demo.py.

Aufruf (im Projektordner):  python scripts/make_demo_fixture.py
"""

from __future__ import annotations

import json

from karaoke.demo import FIXTURE_PATH, demo_lyrics_document


def main() -> None:
    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    document = demo_lyrics_document()
    FIXTURE_PATH.write_text(
        json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    words = sum(len(line["words"]) for line in document["lines"])
    print(f"{FIXTURE_PATH}: {len(document['lines'])} Zeilen, {words} Wörter")


if __name__ == "__main__":
    main()
