# Karaoke für Windows

Lokale Karaoke-Web-App für Windows 10 und 11. Du lädst einen Song hoch oder fügst einen
YouTube-Link ein, die App entfernt den Gesang, besorgt den Text mit Zeitstempeln und zeigt
ihn im Browser wortgenau synchron zur Instrumentalspur an. Die Modelle laufen auf dem
eigenen Rechner: kein Docker, keine Cloud-Dienste.

Ausgelegt ist sie auf Grafikkarten mit 8 GB Speicher von NVIDIA oder AMD. Ohne nutzbare
Grafikkarte rechnet alles auf der CPU.

![Player: der Text läuft wortgenau mit, gesungene Wörter sind eingefärbt](docs/screenshots/player.png)

![Startseite: Upload per Datei oder YouTube-Link, Verarbeitung in Schritten, Bibliothek](docs/screenshots/startseite.png)

> **Stand: auf einem Rechner geprüft** (Dezember 2026, Windows 11, AMD Ryzen 9 7950X,
> AMD Radeon RX 7900 XTX). Der Weg mit NVIDIA-Karte konnte nicht ausgeführt werden.
> Einzelheiten und offene Punkte stehen unter [Prüfstand](#prüfstand).

Die Fassung für macOS liegt unter
[darkprotocol/MacOS-Karaoke](https://github.com/darkprotocol/MacOS-Karaoke).

## Schnellstart

1. Auf GitHub **Code → Download ZIP** wählen und das Archiv entpacken.
2. Im entpackten Ordner `start.bat` doppelklicken.

Mehr ist nicht nötig. Es muss vorher nichts installiert sein: kein Python, kein ffmpeg,
kein Ollama, kein CUDA-Toolkit. Der erste Start braucht Internet und lädt rund 8,6 GB:

| Was | Wohin | Größe |
|---|---|---|
| uv (eine Datei, mit Prüfsumme geprüft) | `.tools\` | 16 MB |
| Python 3.12 und alle Pakete, inklusive ffmpeg als Paket | `.tools\`, `.venv\` | 1,2 GB |
| llama.cpp für das Sprachmodell (Vulkan- und CPU-Fassung, mit Prüfsumme geprüft) | `.tools\` | 64 MB |
| Demucs `htdemucs_ft` | `models\` | 0,3 GB |
| Whisper `large-v3-turbo` für faster-whisper | `models\` | 1,6 GB |
| Qwen `Qwen3.5-9B-Q4_K_M.gguf` | `models\` | 5,7 GB |

Mit NVIDIA-Karte kommen rund 2 GB für PyTorch mit CUDA dazu.

Danach öffnet sich <http://localhost:8080>. Spätere Starts brauchen kein Internet mehr.

Nichts außerhalb des Projektordners wird verändert. **Ordner löschen = alles weg.**
Einzige Ausnahme ist die Verknüpfung auf dem Desktop, falls du sie anlegst.

Zeigt Windows beim ersten Doppelklick die Meldung „Der Computer wurde durch Windows
geschützt“, liegt das daran, dass die Datei aus dem Internet stammt. Über „Weitere
Informationen“ lässt sie sich trotzdem ausführen.

### Befehle

In der Eingabeaufforderung im Projektordner:

| Befehl | Wirkung |
|---|---|
| `start.bat` | einrichten (falls nötig), starten und im Browser öffnen |
| `start.bat background` | im Hintergrund starten, ohne Fenster |
| `start.bat open` | im Hintergrund starten (falls nötig) und im Browser öffnen |
| `start.bat stop` | Hintergrund-Instanz beenden |
| `start.bat status` | läuft die App? |
| `start.bat desktop` | Verknüpfung „Karaoke“ auf dem Desktop anlegen |
| `start.bat setup` | nur einrichten, nicht starten |
| `start.bat check` | Prüfliste ausführen (Grafikkarte, Modelle, Zeiten) |
| `start.bat update-ytdlp` | yt-dlp aktualisieren, wenn YouTube-Links nicht mehr laden |
| `start.bat test` | Tests ausführen |

Die Verknüpfung auf dem Desktop startet die App im Hintergrund und öffnet den Browser.
Beendet wird sie mit `start.bat stop`. Das Protokoll liegt in `data\logs\server.log`.

## Was auf der Grafikkarte läuft

| Schritt | NVIDIA | AMD | ohne Grafikkarte |
|---|---|---|---|
| Stimmtrennung (Demucs) | Grafikkarte über CUDA | CPU | CPU |
| Texterkennung (Whisper) | CPU | CPU | CPU |
| Sprachmodell (Qwen) | Grafikkarte über Vulkan | Grafikkarte über Vulkan | CPU |

Dahinter stehen drei Entscheidungen:

- **Sprachmodell über llama.cpp mit Vulkan.** Das ist der einzige Weg, der unter Windows
  mit einem fertigen Programm auf NVIDIA und AMD gleichermaßen läuft. Die App wählt gezielt
  die dedizierte Grafikkarte. Die Grafik im Prozessor wird nicht automatisch benutzt: Im
  Test hat sie das Modell von 115 auf 68 Token pro Sekunde gebremst.
- **Demucs nur mit NVIDIA auf der Grafikkarte.** PyTorch gibt es für Windows als CPU- und
  als CUDA-Fassung, für AMD nicht. Mit NVIDIA-Karte installiert `start.bat` automatisch die
  CUDA-Fassung. Schlägt die Grafikkarte fehl, wird auf der CPU neu gerechnet.
- **Whisper auf der CPU.** faster-whisper bräuchte für NVIDIA CUDA-12-Bibliotheken, die
  nicht zur aktuellen PyTorch-Fassung passen. Auf der CPU dauert ein Song von vier Minuten
  im Test 34 s.

**8 GB Grafikspeicher.** Die Modelle laufen nacheinander, nie gleichzeitig. Das Sprachmodell
ist der größte Verbraucher: llama.cpp veranschlagt für Qwen Q4_K_M mit 8192 Token Kontext
5,3 GB. Reicht der freie Grafikspeicher nicht, lagert llama.cpp selbsttätig einen Teil auf
die CPU aus. Nachgestellt mit 4 GB freiem Speicher: 23 von 33 Schichten auf der Karte,
23 Token pro Sekunde statt 11 auf der CPU allein.

Das Sprachmodell läuft als eigener Prozess (`llama-server.exe`), den die App nur für die
Dauer des Schritts startet, nur auf `127.0.0.1` an einem freien Port. Danach wird er
beendet; damit ist auch der Grafikspeicher sicher wieder frei. Ein dauerhaft laufender
Dienst ist nicht nötig.

## Bedienung

**Hochladen.** Auf der Startseite eine Datei wählen (mp3, wav, flac, m4a) oder einen
YouTube-Link einfügen. Optional Titel, Interpret und Sprache angeben. Die Sprache wird sonst
automatisch erkannt. Die Verarbeitung läuft im Hintergrund, immer nur ein Song gleichzeitig;
weitere Uploads warten in der Schlange. Jeder Schritt zeigt Status, Fortschritt und Dauer.

**Songtext automatisch suchen.** Ist „Songtext online suchen (LRCLIB)“ angekreuzt, fragt
die App die freie Datenbank [LRCLIB](https://lrclib.net) nach dem Text. Gesucht wird mit
Titel, Interpret und Songlänge; Zusätze wie „(Official Video)“ werden vorher entfernt, und
„Interpret - Titel“ im Titel wird erkannt.

- **Treffer:** Der Text ersetzt die eigene Texterkennung und wird auf die Aufnahme
  ausgerichtet. Whisper läuft weiterhin, aber nur noch für die Zeiten; Qwen entfällt.
- **Treffer mit Zeilenzeiten:** Sie dienen als Anker, damit jede Zeile zur richtigen Zeit
  erscheint, auch wo Whisper nichts erkannt hat.
- **Kein Treffer** oder ein Text, der nicht zur Aufnahme passt (unter 25 % der Wörter
  wiedergefunden): Es bleibt bei der eigenen Erkennung mit Whisper und Qwen.

Die Suche lässt sich pro Song abwählen, im Editor unter „Neu verarbeiten“ nachholen und mit
`LYRICS_LOOKUP=0` ganz abschalten. Übertragen werden nur Titel, Interpret und Songlänge.
Songtexte sind urheberrechtlich geschützt; sie bleiben in der eigenen Bibliothek unter `data\`.

**Eigenen Songtext einfügen (optional).** Ein beim Hochladen eingefügter Text hat immer
Vorrang. Wortlaut und Zeilenumbrüche werden übernommen und nur zeitlich an der Aufnahme
ausgerichtet. Abschnittsmarken wie `[Chorus]` oder `Strophe 2:` werden ignoriert.

**YouTube-Link.** Die App lädt nur die Tonspur eines einzelnen Videos (mit `yt-dlp`),
übernimmt Titel und Kanal, sofern nichts eingetragen wurde, und verarbeitet sie wie eine
Datei. Playlists, Livestreams und Videos über 20 Minuten werden abgelehnt.

- Neben der Songtext-Suche ist das die einzige Funktion, die zur Laufzeit einen fremden
  Dienst anspricht. Beide sind abwählbar; alles andere läuft ohne Internet.
- Bitte nur Inhalte laden, die man laden darf. Die Nutzungsbedingungen von YouTube und das
  Urheberrecht gelten unabhängig von dieser App.
- Wenn Links plötzlich nicht mehr laden, hilft meist `start.bat update-ytdlp`.

**Player.** Spielt das Instrumental, zeigt die aktuelle und die nächste Zeile und färbt
die Wörter beim Singen ein. Vor einem Einsatz nach längerer Pause läuft ein Einzähler.

| Bedienelement | Funktion |
|---|---|
| Lautstärke | Gesamtlautstärke der Wiedergabe (0 bis 100 %) |
| Original-Gesang | mischt den isolierten Gesang dazu (0 bis 100 %) |
| Text-Versatz | verschiebt den Text um bis zu ±2 s; positiv = Text später |
| Vollbild | Knopf, Taste `F` oder Doppelklick auf den Text |
| Tasten | Leertaste Start/Pause, `←`/`→` 5 s springen, `↑`/`↓` Lautstärke |

**Editor.** Wort anklicken, um Text, Start und Ende zu ändern. Zeilen lassen sich
verschieben, verbinden und teilen. Unter „Neu verarbeiten“ kannst du nachträglich einen Text
einfügen, die Sprache ändern oder alles neu rechnen lassen.

## Einstellungen

`.env.example` nach `.env` kopieren und anpassen. Die wichtigsten Werte:

| Variable | Standard | Bedeutung |
|---|---|---|
| `HOST` | `127.0.0.1` | `0.0.0.0` macht die App im Heimnetz erreichbar (kein Passwortschutz) |
| `PORT` | `8080` | Port der Web-App |
| `LLM_FILE` | `Qwen3.5-9B-Q4_K_M.gguf` | GGUF-Datei; `Q6_K` ist genauer und größer, `Q3_K_M` kleiner |
| `LLM_ENABLED` | `1` | `0` = ohne Sprachmodell, Text bleibt unkorrigiert |
| `LLM_GPU` | `auto` | `off` = Sprachmodell immer auf der CPU; `Vulkan1` = genau dieses Gerät |
| `LLM_CONTEXT` | `8192` | Kontextgröße; kleiner spart Grafikspeicher |
| `DEMUCS_DEVICE` | `auto` | `cpu` erzwingt die CPU |
| `TORCH_BACKEND` | automatisch | `cpu` oder `cuda` legt die PyTorch-Fassung fest |
| `LYRICS_LOOKUP` | `1` | `0` = Songtexte nie online suchen |
| `MAX_DOWNLOAD_MINUTES` | `20` | längstes Video, das per YouTube-Link geladen wird |

Welche Geräte llama.cpp sieht, zeigt `start.bat check`.

## So arbeitet die Pipeline

| Schritt | Werkzeug | Ergebnis |
|---|---|---|
| 0. Herunterladen (nur bei Link) | yt-dlp, JavaScript-Laufzeit aus dem Paket `deno` | Tonspur |
| 1. Umwandeln | ffmpeg (aus dem Paket `imageio-ffmpeg`) | WAV, 44,1 kHz, Stereo |
| 2. Gesang trennen | Demucs `htdemucs_ft` | `vocals.m4a`, `instrumental.m4a` |
| 3. Text erkennen | faster-whisper, nur in den gesungenen Abschnitten | `transcript.json` |
| 4. Text aufbereiten | Alignment eines eingefügten oder gefundenen Textes, sonst Qwen über llama.cpp | Zeilen |
| 5. Speichern | | `lyrics.json` |

**Stimmtrennung.** `htdemucs_ft` besteht aus vier Modellen, von denen genau eines den
Gesang liefert. Die App rechnet nur dieses eine und bildet das Instrumental als Original
minus Gesang. Das ist etwa viermal schneller, und Gesang plus Instrumental ergeben zusammen
wieder exakt das Original.

**Qwen fasst keine Zeitstempel an.** Das Modell bekommt nur die Wörter mit Index und liefert
striktes JSON:

```json
{"corrections": [{"i": 12, "text": "Herz"}], "line_breaks": [5, 11, 17]}
```

llama.cpp schränkt die Antwort schon beim Erzeugen auf dieses Schema ein, der Denkmodus ist
abgeschaltet. Geprüft wird die Antwort danach trotzdem: Indizes im gültigen Bereich,
höchstens die Hälfte der Wörter geändert. Ist sie ungültig, bleibt der Abschnitt
unkorrigiert. Die Zeitstempel kommen in jedem Fall unverändert von Whisper.

**Damit die Anzeige nicht hängt.** Aus der isolierten Gesangsspur wird ermittelt, wo
gesungen wird. Whisper bekommt nur diese Abschnitte; bleibt danach mehr als 15 % des
Gesangs ohne Wort, läuft ein zweiter Durchlauf, und das Ergebnis mit weniger Lücken zählt.
Wortschwälle von mehr als 7 Wörtern pro Sekunde werden entfernt. Start und Ende jedes
Wortes werden an den hörbaren Gesang herangerückt.

**Eigener oder gefundener Text.** Der Text wird mit einem Sequenz-Alignment (dynamische
Programmierung) auf die Whisper-Wörter abgebildet. `difflib.SequenceMatcher` reicht dafür
nicht: Es verankert zuerst den längsten gleichen Block und ordnet bei wiederholten Refrains
gern den falschen zu. Liegen Zeilenzeiten aus LRCLIB vor, behält eine gut erkannte Zeile
ihre Zeiten aus der Aufnahme; eine schlecht erkannte wird in ihr Zeitfenster gesetzt und
folgt dort dem hörbaren Gesang.

### Datenformat

`data\songs\<id>\lyrics.json`:

```json
{
  "version": 1,
  "language": "de",
  "source": "whisper+llm",
  "lines": [
    {
      "start": 4.8,
      "end": 7.16,
      "words": [
        {"text": "Bruder", "start": 4.8, "end": 5.96},
        {"text": "Jakob,", "start": 6.0, "end": 7.16}
      ]
    }
  ]
}
```

`source` ist `whisper+llm`, `whisper` (ohne LLM), `user_lyrics` (eigener Text), `lrclib`
(online gefundener Text) oder `demo`. Zeiten sind Sekunden ab Songbeginn.

### Aufbau

```
start.bat                Einrichtung und Start
karaoke\
  api.py                 FastAPI: REST-API, Mediendateien, Frontend
  jobs.py                Warteschlange, ein Worker-Thread, Sperre des Ruhezustands
  tools.py               llama.cpp laden, Grafikkarte wählen
  db.py                  SQLite (Songs, Jobs)
  alignment.py           Text -> Whisper-Zeitstempel, Zeilenanker
  timing.py              Wortzeiten an der Gesangsspur ausrichten
  llm_merge.py           Prompt, JSON-Prüfung, Zusammenführen
  lyrics.py              Datenmodell, Zeilenbildung ohne LLM
  setup_models.py        Downloads
  demo.py                Beispielsong
  pipeline\
    runner.py            Ablauf der Schritte
    separate.py          Demucs
    transcribe.py        faster-whisper
    llm.py               Qwen über llama-server
    download.py          YouTube-Link mit yt-dlp
    lyrics_lookup.py     Songtext-Suche bei LRCLIB
    fake.py              Attrappen für Tests und Entwicklung
  static\                Frontend (HTML, CSS, JavaScript ohne Framework)
scripts\check.py         Prüfliste
tests\                   Tests
```

Während ein Song verarbeitet wird, verhindert die App den Ruhezustand von Windows.

## Prüfstand

### Ausgeführt (Windows 11, Ryzen 9 7950X mit 16 Kernen, Radeon RX 7900 XTX, 64 GB RAM)

| Punkt | Ergebnis |
|---|---|
| Einrichtung | `start.bat setup` auf einem Rechner ohne uv: uv mit Prüfsumme, Python 3.12.16, Pakete, llama.cpp mit Prüfsumme, alle Modelle; Ordnergröße danach 8,6 GB |
| Tests | 194 bestanden, über `start.bat test` |
| Demucs | auf der CPU, 50 s Audio in 9,7 s |
| faster-whisper | auf der CPU, Wort-Zeitstempel und automatische Spracherkennung |
| Qwen über llama.cpp | auf der AMD-Karte über Vulkan mit 115 Token pro Sekunde, gültiges JSON, Denkmodus aus |
| CPU-Rückfall des Sprachmodells | mit `LLM_GPU=off`: 11 Token pro Sekunde, gleiches Ergebnis |
| Wenig Grafikspeicher | mit nachgestellten 4 GB lagert llama.cpp 10 von 33 Schichten auf die CPU aus |
| Kompletter Song | siehe Zeiten unten |
| Hintergrundbetrieb | `background`, `open`, `status`, `stop`; Vordergrundstart mit `start.bat` |
| Oberfläche | Startseite, Player und Wortfärbung im Browser |
| YouTube-Link | Tonspur eines frei lizenzierten Videos geladen und umgewandelt; yt-dlp und deno liegen im Projektordner |

### Gemessene Zeiten

Ein Pop-Song von 3:53 min (MP3) auf dem oben genannten Rechner:

| Schritt | Dauer | Wo |
|---|---|---|
| Umwandeln | 0,4 s | |
| Gesang trennen | 42,1 s | CPU |
| Text erkennen | 34,0 s | CPU |
| Text aufbereiten | 5,5 s | Grafikkarte (Qwen) |
| **Gesamt** | **82 s** | |

Mit Treffer bei der Songtext-Suche dauert „Text aufbereiten“ 0,5 s. Demucs und Whisper
hängen an der CPU; auf einem Prozessor mit weniger Kernen dauern sie entsprechend länger.

### Nicht geprüft

- **Alles mit NVIDIA-Karte:** die automatische Wahl der CUDA-Fassung von PyTorch, Demucs
  auf der Grafikkarte und Qwen über Vulkan auf NVIDIA. Die Fassung mit CUDA wurde nie
  installiert, weil der Testrechner keine NVIDIA-Karte hat.
- **Eine echte 8-GB-Karte.** Die Aussage dazu stützt sich auf den von llama.cpp gemeldeten
  Bedarf (5,3 GB) und auf nachgestellt knappen Speicher auf einer 24-GB-Karte.
- **Ein Rechner ganz ohne Grafikkarte oder ohne Vulkan.** Geprüft ist der CPU-Weg über die
  Einstellung `LLM_GPU=off` und der Rückfall mit einem nachgebauten Programm im Test.
- **Doppelklick im Explorer** auf `start.bat` und auf die Desktop-Verknüpfung. Ausgeführt
  wurden dieselben Befehle über die Eingabeaufforderung.
- Windows 10, schwächere Prozessoren, Pfade mit Leerzeichen oder Umlauten.
- `start.bat update-ytdlp`.
- Ein kompletter Song über einen YouTube-Link. Geprüft ist unter Windows das Herunterladen
  und Umwandeln eines frei lizenzierten Videos (10:35 min in 3 s).

## Bekannte Grenzen

- Bei Aufnahmen ohne Gesang erfindet Whisper mitunter Wörter.
- Die Stimmtrennung ist nie perfekt; Reste des Gesangs können im Instrumental bleiben.
- Whisper verhört sich bei Gesang häufiger als bei Sprache. Am genauesten wird es mit
  einem gefundenen oder eingefügten Songtext.
- Sehr lange Dateien belegen im Browser viel Arbeitsspeicher (ca. 40 MB pro Minute).
- Die App hat keine Benutzerverwaltung und keinen Passwortschutz.

## Lizenz

Der Code dieses Projekts steht unter der [MIT-Lizenz](LICENSE).

Die Modelle und Programme, die `start.bat` nachlädt, gehören nicht zum Repository und haben
eigene Lizenzen, unter anderem Demucs (MIT), Whisper (MIT), Qwen (Apache 2.0), llama.cpp
(MIT), yt-dlp (Unlicense) und ffmpeg (GPL/LGPL, als Programm aus dem Paket `imageio-ffmpeg`).

## Alles entfernen

```bat
start.bat stop
```

Danach den Projektordner löschen und, falls angelegt, die Verknüpfung „Karaoke“ auf dem
Desktop.
