import { AudioEngine } from "/static/audio-engine.js";
import { api, debounce, formatTime, h, songIdFromUrl } from "/static/common.js";

const $ = (id) => document.getElementById(id);
const songId = songIdFromUrl();
const engine = new AudioEngine();

// Wie lange eine Zeile nach ihrem letzten Wort noch stehen bleibt
const HOLD_SECONDS = 0.6;
// Ab dieser Pause vor einer Zeile wird ein Einzaehler gezeigt
const COUNTDOWN_GAP = 4;
const COUNTDOWN_DOTS = 4;

let lines = [];
let lyricsOffset = 0;      // Sekunden; positiv = Text erscheint spaeter
let shownIndex = -2;       // aktuell dargestellte Zeile (-2 = noch nichts)
let wordNodes = [];
let seeking = false;

// --------------------------------------------------------------- Anzeige

/** Index der Zeile, die gerade gesungen wird oder als naechste kommt. */
function lineIndexAt(t) {
  for (let i = 0; i < lines.length; i += 1) {
    const nextStart = i + 1 < lines.length ? lines[i + 1].start : Infinity;
    // Eine Zeile bleibt bis kurz nach ihrem Ende stehen, aber nie ueber den Start der naechsten hinaus.
    if (t < Math.min(lines[i].end + HOLD_SECONDS, nextStart)) return i;
  }
  return lines.length;
}

function showLine(index) {
  shownIndex = index;
  const current = $("line-current");
  const next = $("line-next");
  wordNodes = [];
  current.replaceChildren();
  next.replaceChildren();
  if (index < lines.length) {
    lines[index].words.forEach((word, i) => {
      const node = h("span", { class: "word" }, word.text + (i < lines[index].words.length - 1 ? " " : ""));
      wordNodes.push(node);
      current.append(node);
    });
    current.classList.remove("enter");
    void current.offsetWidth; // Animation neu ausloesen
    current.classList.add("enter");
  }
  if (index + 1 < lines.length) {
    next.textContent = lines[index + 1].words.map((w) => w.text).join(" ");
  }
}

function updateCountdown(t, index) {
  const node = $("countdown");
  if (index >= lines.length) { node.textContent = ""; return; }
  const start = lines[index].start;
  const previousEnd = index > 0 ? lines[index - 1].end : 0;
  const remaining = start - t;
  if (remaining <= 0 || start - previousEnd < COUNTDOWN_GAP) { node.textContent = ""; return; }
  if (remaining > COUNTDOWN_DOTS) {
    node.textContent = `♪  ${Math.ceil(remaining)} s`;
  } else {
    node.textContent = "●".repeat(Math.ceil(remaining));
  }
}

// ------------------------------------------------- Aussetzer protokollieren
// Bleibt die Anzeige stehen, obwohl die Musik laeuft, landet eine Zeile mit den
// Messwerten im Protokoll der App (data/logs/server.log). Das dient nur der Fehlersuche.
const watch = { frameWall: 0, moveWall: 0, lastT: -1, sent: 0, lastSent: 0 };

function reportStall(event, extra) {
  const wall = performance.now();
  if (watch.sent >= 40 || wall - watch.lastSent < 3000) return;
  watch.sent += 1;
  watch.lastSent = wall;
  const data = { ...extra, ...engine.diagnostics(), line: shownIndex, visible: !document.hidden };
  console.warn("Karaoke:", event, data);
  api("/api/log", { method: "POST", json: { source: "player", event, data } }).catch(() => {});
}

function watchForStalls(t) {
  const wall = performance.now();
  if (!engine.playing || document.hidden) {
    watch.frameWall = wall; watch.moveWall = wall; watch.lastT = t;
    return;
  }
  // 1. Der Browser hat lange kein Bild geliefert (frameWall setzt nur renderLoop).
  //    Die Anzeige wird dann vom Zeitgeber in startRenderFallback weitergefuehrt.
  if (watch.frameWall && wall - watch.frameWall > 700) {
    reportStall("Bildpause", { ms: Math.round(wall - watch.frameWall) });
    watch.frameWall = wall;
  }
  // 2. Bilder kommen, aber die Songzeit laeuft nicht weiter.
  if (Math.abs(t - watch.lastT) > 0.02) {
    watch.lastT = t;
    watch.moveWall = wall;
  } else if (wall - watch.moveWall > 700) {
    reportStall("Zeit steht", { ms: Math.round(wall - watch.moveWall) });
    watch.moveWall = wall;
  }
}

let lastRenderWall = 0;

/** Bringt die Anzeige auf den Stand der aktuellen Songzeit. */
function render() {
  lastRenderWall = performance.now();
  const audioTime = engine.currentTime;
  const t = engine.heardTime - lyricsOffset;
  watchForStalls(t);

  const index = lineIndexAt(t);
  if (index !== shownIndex) showLine(index);
  if (index < lines.length) {
    const words = lines[index].words;
    for (let i = 0; i < words.length; i += 1) {
      const word = words[i];
      const span = Math.max(word.end - word.start, 0.01);
      const p = Math.max(0, Math.min(1, (t - word.start) / span));
      wordNodes[i].style.setProperty("--p", `${(p * 100).toFixed(1)}%`);
      wordNodes[i].classList.toggle("sung", p > 0);
    }
  }
  updateCountdown(t, index);

  if (lines.length && index >= lines.length) {
    $("message").textContent = engine.playing ? "♪" : "Ende";
  } else if (lines.length) {
    $("message").textContent = "";
  }

  if (!seeking) $("seek").value = audioTime;
  $("time").textContent = `${formatTime(audioTime)} / ${formatTime(engine.duration)}`;
  $("play").textContent = engine.playing ? "❚❚" : "▶";
}

/** Normalfall: einmal pro Bild des Browsers. */
function renderLoop() {
  watch.frameWall = performance.now();
  render();
  requestAnimationFrame(renderLoop);
}

/**
 * Rueckfall: Liefert der Browser zeitweise keine Bilder (das kommt vor, wenn er das
 * Fenster fuer verdeckt haelt), aktualisiert ein Zeitgeber die Anzeige trotzdem.
 */
function startRenderFallback() {
  setInterval(() => {
    if (performance.now() - lastRenderWall > 250) render();
  }, 100);
}

// ------------------------------------------------------------- Bedienung

// Aenderungen beider Regler sammeln und gemeinsam speichern
let pendingSettings = {};
const flushSettings = debounce(() => {
  const fields = pendingSettings;
  pendingSettings = {};
  api(`/api/songs/${songId}`, { method: "PATCH", json: fields }).catch(() => {});
}, 500);
function saveSettings(fields) {
  Object.assign(pendingSettings, fields);
  flushSettings();
}

// Die Gesamtlautstaerke gilt fuer alle Songs und wird in diesem Browser gemerkt.
const VOLUME_KEY = "karaoke.volume";

function setVolume(percent, save = true) {
  const value = Math.max(0, Math.min(100, Math.round(percent)));
  engine.setVolume(value / 100);
  $("volume").value = value;
  $("volume-out").textContent = value > 0 ? `${value} %` : "stumm";
  if (save) {
    try { localStorage.setItem(VOLUME_KEY, String(value)); } catch { /* privater Modus */ }
  }
}

function storedVolume() {
  try {
    const value = Number(localStorage.getItem(VOLUME_KEY));
    return localStorage.getItem(VOLUME_KEY) !== null && Number.isFinite(value) ? value : 100;
  } catch {
    return 100;
  }
}

function setVocals(percent, save = true) {
  engine.setGain("vocals", percent / 100);
  $("vocals").value = percent;
  $("vocals-out").textContent = percent > 0 ? `${percent} %` : "aus";
  if (save) saveSettings({ vocals_volume: percent / 100 });
}

function setOffset(seconds, save = true) {
  lyricsOffset = seconds;
  $("offset").value = seconds;
  const sign = seconds > 0 ? "+" : seconds < 0 ? "−" : "";
  $("offset-out").textContent = `${sign}${Math.abs(seconds).toFixed(2).replace(".", ",")} s`;
  $("offset-out").title = seconds > 0 ? "Text erscheint später" : seconds < 0 ? "Text erscheint früher" : "";
  if (save) saveSettings({ lyrics_offset: seconds });
}

$("play").addEventListener("click", (event) => {
  // event.detail zaehlt die Klicks: Der zweite Klick eines Doppelklicks soll nicht
  // gleich wieder pausieren.
  if (event.detail > 1) return;
  engine.toggle();
});
$("volume").addEventListener("input", (e) => setVolume(Number(e.target.value)));
$("vocals").addEventListener("input", (e) => setVocals(Number(e.target.value)));
$("offset").addEventListener("input", (e) => setOffset(Number(e.target.value)));
$("offset-reset").addEventListener("click", () => setOffset(0));
$("seek").addEventListener("input", () => { seeking = true; });
$("seek").addEventListener("change", (e) => { engine.seek(Number(e.target.value)); seeking = false; });

function toggleFullscreen() {
  const stage = $("stage");
  const active = document.fullscreenElement || document.webkitFullscreenElement;
  if (active) {
    (document.exitFullscreen || document.webkitExitFullscreen).call(document);
  } else if (stage.requestFullscreen) {
    stage.requestFullscreen().catch(() => {});
  } else if (stage.webkitRequestFullscreen) {
    stage.webkitRequestFullscreen(); // aeltere Safari-Versionen
  }
}
$("fullscreen").addEventListener("click", toggleFullscreen);
$("lyrics-area").addEventListener("dblclick", toggleFullscreen);

document.addEventListener("keydown", (event) => {
  if (event.target.tagName === "INPUT" && event.target.type !== "range") return;
  if (event.code === "Space") {
    event.preventDefault();
    // Gedrueckt gehaltene Taste nicht als viele Tastendruecke werten.
    if (event.repeat) return;
    // Ein fokussierter Knopf wuerde beim Loslassen der Leertaste zusaetzlich "klicken".
    if (document.activeElement instanceof HTMLButtonElement) document.activeElement.blur();
    if (!$("play").disabled) engine.toggle();
  }
  else if (event.key === "f" || event.key === "F") toggleFullscreen();
  else if (event.target.tagName !== "INPUT" && event.key === "ArrowUp") { event.preventDefault(); setVolume(Number($("volume").value) + 5); }
  else if (event.target.tagName !== "INPUT" && event.key === "ArrowDown") { event.preventDefault(); setVolume(Number($("volume").value) - 5); }
  else if (event.key === "ArrowLeft") { event.preventDefault(); engine.seek(engine.currentTime - 5); }
  else if (event.key === "ArrowRight") { event.preventDefault(); engine.seek(engine.currentTime + 5); }
});

// Bedienleiste beim Singen ausblenden, bei Mausbewegung wieder zeigen
let idleTimer = null;
function wake() {
  document.body.classList.remove("idle");
  clearTimeout(idleTimer);
  idleTimer = setTimeout(() => {
    if (engine.playing) document.body.classList.add("idle");
  }, 3000);
}
for (const type of ["mousemove", "mousedown", "keydown", "touchstart"]) document.addEventListener(type, wake);

// Beim Verlassen der Seite (z. B. "Bibliothek") den Ton sicher beenden. Manche Browser
// behalten die Seite sonst im Zwischenspeicher fuer "Zurueck" am Leben.
window.addEventListener("pagehide", () => engine.destroy());
window.addEventListener("pageshow", (event) => { if (event.persisted) location.reload(); });

// ------------------------------------------------------------------ Start

async function main() {
  if (!songId) { $("message").textContent = "Kein Song gewählt."; return; }
  try {
    const song = await api(`/api/songs/${songId}`);
    document.title = `${song.title} – Karaoke`;
    $("song-title").textContent = song.title;
    $("song-artist").textContent = song.artist || "";
    $("edit-link").href = `/editor?id=${songId}`;
    if (!song.has_audio) throw new Error("Dieser Song ist noch nicht fertig verarbeitet.");

    const lyrics = song.has_lyrics ? await api(`/api/songs/${songId}/lyrics`) : { lines: [] };
    lines = lyrics.lines || [];

    await engine.load({
      instrumental: `/media/${songId}/instrumental.m4a`,
      vocals: `/media/${songId}/vocals.m4a`,
    });
    setVolume(storedVolume(), false);
    setVocals(Math.round((song.vocals_volume || 0) * 100), false);
    setOffset(song.lyrics_offset || 0, false);
    $("seek").max = engine.duration;
    $("seek").disabled = false;
    $("play").disabled = false;
    // Mit ?t=Sekunden in der Adresse beginnt der Song an dieser Stelle (pausiert).
    const startAt = Number(new URLSearchParams(location.search).get("t"));
    if (startAt > 0) engine.seek(startAt);
    $("message").textContent = lines.length ? "" : "Für diesen Song gibt es keinen Text.";
    engine.onended = wake;
    api("/api/log", {
      method: "POST",
      json: { source: "player", event: "geladen", data: { browser: navigator.userAgent, song: songId } },
    }).catch(() => {});
    wake();
    requestAnimationFrame(renderLoop);
    startRenderFallback();
  } catch (error) {
    $("message").textContent = error.message;
    $("message").classList.add("error-text");
  }
}

main();
