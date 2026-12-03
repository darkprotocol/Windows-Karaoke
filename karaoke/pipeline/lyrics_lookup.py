"""Songtext anhand von Titel und Interpret in der freien Datenbank LRCLIB suchen.

LRCLIB (https://lrclib.net) braucht weder Anmeldung noch Schluessel. Ein Treffer
liefert den Text und oft auch eine Startzeit pro Zeile. Der Text wird danach wie
ein von Hand eingefuegter Songtext auf die Aufnahme ausgerichtet; die Zeilenzeiten
dienen als Anker.

Dabei gehen Titel, Interpret und Songlaenge an den Dienst, sonst nichts. Die Suche
laesst sich pro Song und in .env (LYRICS_LOOKUP=0) abschalten. Schlaegt sie fehl,
arbeitet die App ohne sie weiter.
"""

from __future__ import annotations

import json
import logging
import re
import urllib.error
import urllib.parse
import urllib.request
from difflib import SequenceMatcher
from typing import Any

from ..alignment import normalize
from .interfaces import FoundLyrics

log = logging.getLogger(__name__)

API_URL = "https://lrclib.net/api/search"
USER_AGENT = "karaoke-local/0.1"
TIMEOUT_SECONDS = 12
# Nur bei so kleiner Abweichung der Songlaenge passen auch die Zeilenzeiten
SYNC_DURATION_TOLERANCE = 4.0
MIN_TITLE_SIMILARITY = 0.75
MIN_ARTIST_SIMILARITY = 0.6

# Zusaetze in Klammern, die nicht zum Titel gehoeren (typisch fuer Videotitel und Dateinamen)
_NOISE = re.compile(
    r"official|offiziell|video|audio|lyric|songtext|visuali[sz]er|remaster|"
    r"\bhd\b|\bhq\b|\b4k\b|\bmv\b|karaoke|\blive\b|version|edit\b|\bfeat\b|\bft\b|explicit|"
    r"full album|original",
    re.IGNORECASE,
)
_BRACKETS = re.compile(r"[\(\[\{][^\)\]\}]*[\)\]\}]")
_LRC_TIME = re.compile(r"\[(\d{1,3}):(\d{1,2}(?:[.:]\d{1,3})?)\]")
_LRC_TAG = re.compile(r"^\[[a-zA-Z#]+:.*\]$")


def clean_title(title: str) -> str:
    """Entfernt Zusaetze wie "(Official Video)" oder "[HD]" und ueberfluessige Zeichen."""
    def drop_noise(match: re.Match) -> str:
        return " " if _NOISE.search(match.group(0)) else match.group(0)

    cleaned = _BRACKETS.sub(drop_noise, title)
    cleaned = re.split(r"\s[|｜]\s", cleaned)[0]          # "Titel | Kanalname"
    cleaned = re.sub(r"\.(mp3|wav|flac|m4a)$", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.replace("_", " ").strip(" -–—\"'“”„")
    return re.sub(r"\s{2,}", " ", cleaned)


def query_candidates(title: str, artist: str) -> list[tuple[str, str]]:
    """Moegliche Suchanfragen als (Interpret, Titel), die aussichtsreichste zuerst."""
    title, artist = clean_title(title), artist.strip()
    candidates: list[tuple[str, str]] = []
    # "Interpret - Titel" im Titel ist verlaesslicher als ein Kanalname als Interpret
    parts = re.split(r"\s[-–—]\s", title, maxsplit=1)
    if len(parts) == 2 and all(part.strip() for part in parts):
        candidates.append((parts[0].strip(), clean_title(parts[1])))
    if artist:
        candidates.append((artist, title))
    candidates.append(("", title))
    unique: list[tuple[str, str]] = []
    for candidate in candidates:
        if candidate[1] and candidate not in unique:
            unique.append(candidate)
    return unique


def parse_lrc(text: str) -> list[tuple[float, str]]:
    """Zerlegt zeilengenaue Songtexte ("[01:23.45] Text") in (Sekunden, Text), nach Zeit sortiert."""
    entries: list[tuple[float, str]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or _LRC_TAG.match(line):
            continue
        stamps = list(_LRC_TIME.finditer(line))
        if not stamps or stamps[0].start() != 0:
            continue
        content = _LRC_TIME.sub("", line).strip()
        if not content:
            continue  # leere Zeile = Pause
        for stamp in stamps:
            seconds = int(stamp.group(1)) * 60 + float(stamp.group(2).replace(":", "."))
            entries.append((seconds, content))
    entries.sort(key=lambda entry: entry[0])
    return entries


def _similarity(a: str, b: str) -> float:
    a, b = normalize(a), normalize(b)
    if not a or not b:
        return 0.0
    if a in b or b in a:
        return max(0.9, SequenceMatcher(None, a, b).ratio())
    return SequenceMatcher(None, a, b).ratio()


def choose_result(
    results: list[dict[str, Any]], title: str, artist: str, duration: float | None
) -> FoundLyrics | None:
    """Waehlt aus den Suchergebnissen den Eintrag, der wirklich zu diesem Song passt."""
    best: tuple[float, FoundLyrics] | None = None
    for item in results:
        if item.get("instrumental"):
            continue
        plain = (item.get("plainLyrics") or "").strip()
        synced = parse_lrc(item.get("syncedLyrics") or "")
        if not plain and not synced:
            continue
        title_score = _similarity(title, clean_title(str(item.get("trackName") or "")))
        if title_score < MIN_TITLE_SIMILARITY:
            continue
        artist_score = _similarity(artist, str(item.get("artistName") or "")) if artist else 0.0
        if artist and artist_score < MIN_ARTIST_SIMILARITY:
            continue
        found_duration = float(item["duration"]) if item.get("duration") else None
        difference = abs(found_duration - duration) if duration and found_duration else None
        times_fit = difference is not None and difference <= SYNC_DURATION_TOLERANCE
        if difference is not None and not times_fit and not artist:
            continue  # ohne Interpret und mit anderer Laenge ist es zu wahrscheinlich ein anderes Lied
        use_times = bool(synced) and (times_fit or duration is None)
        score = title_score + 0.5 * artist_score + (0.4 if times_fit else 0.0) + (0.2 if use_times else 0.0)
        if difference is not None:
            score -= min(difference, 60.0) / 120.0
        found = FoundLyrics(
            text="\n".join(text for _, text in synced) if use_times else (plain or "\n".join(t for _, t in synced)),
            line_times=[seconds for seconds, _ in synced] if use_times else None,
            track=str(item.get("trackName") or ""),
            artist=str(item.get("artistName") or ""),
            duration=found_duration,
        )
        if best is None or score > best[0]:
            best = (score, found)
    return best[1] if best else None


class LrclibFinder:
    def __init__(self, timeout: float = TIMEOUT_SECONDS):
        self.timeout = timeout

    def _search(self, artist: str, title: str) -> list[dict[str, Any]]:
        params = {"track_name": title}
        if artist:
            params["artist_name"] = artist
        request = urllib.request.Request(
            API_URL + "?" + urllib.parse.urlencode(params), headers={"User-Agent": USER_AGENT}
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
        return data if isinstance(data, list) else []

    def find(self, title: str, artist: str, duration: float | None) -> FoundLyrics | None:
        for query_artist, query_title in query_candidates(title, artist):
            try:
                results = self._search(query_artist, query_title)
            except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
                log.warning("Songtext-Suche nicht moeglich (%s), es geht ohne weiter.", exc)
                return None
            found = choose_result(results, query_title, query_artist, duration)
            if found is not None:
                log.info("Songtext gefunden: %s - %s", found.artist, found.track)
                return found
        return None
