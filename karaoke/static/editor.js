import { AudioEngine } from "/static/audio-engine.js";
import { LANGUAGES, api, formatTime, h, languageName, songIdFromUrl } from "/static/common.js";

const $ = (id) => document.getElementById(id);
const songId = songIdFromUrl();
const engine = new AudioEngine();

let song = null;
let documentMeta = {};     // language, source des geladenen Dokuments
let lines = [];            // [{ words: [{ text, start, end }] }]
let selected = null;       // { li, wi } oder null
let dirty = false;
let lineNodes = [];
let chipNodes = [];
let seeking = false;
let playingLine = -1;

const round = (value) => Math.round(value * 100) / 100;
/** Abspielposition in "Textzeit": derselbe Versatz wie im Player. */
const now = () => round(Math.max(0, engine.heardTime - (song ? song.lyrics_offset : 0)));

function markDirty() {
  dirty = true;
  $("save").disabled = false;
  $("save-state").replaceChildren(h("span", { class: "dirty-dot" }, "● "), "Ungespeicherte Änderungen");
}

// ---------------------------------------------------------------- Zeichnen

function renderLines() {
  lineNodes = [];
  chipNodes = [];
  playingLine = -1;
  const container = $("lines");
  container.replaceChildren();
  lines.forEach((line, li) => {
    const chips = line.words.map((word, wi) => h("span", {
      class: "chip" + (selected && selected.li === li && selected.wi === wi ? " selected" : ""),
      title: `${word.start.toFixed(2)} – ${word.end.toFixed(2)} s`,
      onclick: () => select(li, wi),
    }, word.text));
    chipNodes.push(chips);
    const node = h("div", { class: "ed-line" },
      h("button", {
        class: "tiny ghost", type: "button", title: "Ab hier abspielen",
        onclick: () => { engine.seek(Math.max(0, line.words[0].start + song.lyrics_offset - 0.5)); engine.play(); },
      }, "▶"),
      h("span", { class: "t" }, formatTime(line.words[0].start, true)),
      h("div", { class: "ed-words" }, chips),
      h("div", { class: "ed-tools" },
        h("button", { class: "tiny", type: "button", title: "Zeile 0,1 s früher", onclick: () => shiftLine(li, -0.1) }, "−0,1"),
        h("button", { class: "tiny", type: "button", title: "Zeile 0,1 s später", onclick: () => shiftLine(li, 0.1) }, "+0,1"),
        h("button", {
          class: "tiny", type: "button", title: "Zeile so verschieben, dass sie an der Abspielposition beginnt",
          onclick: () => shiftLine(li, now() - line.words[0].start),
        }, "Start = jetzt"),
        li < lines.length - 1
          ? h("button", { class: "tiny", type: "button", title: "Mit der nächsten Zeile verbinden", onclick: () => mergeWithNext(li) }, "verbinden")
          : null,
        h("button", { class: "tiny danger", type: "button", title: "Zeile löschen", onclick: () => deleteLine(li) }, "✕"),
      ),
    );
    lineNodes.push(node);
    container.append(node);
  });
  renderPanel();
}

function renderPanel() {
  const panel = $("word-panel");
  if (!selected) { panel.classList.add("hidden"); return; }
  const word = lines[selected.li].words[selected.wi];
  panel.classList.remove("hidden");
  if (document.activeElement !== $("w-text")) $("w-text").value = word.text;
  if (document.activeElement !== $("w-start")) $("w-start").value = word.start.toFixed(2);
  if (document.activeElement !== $("w-end")) $("w-end").value = word.end.toFixed(2);
  $("w-split").disabled = selected.wi === 0;
}

function select(li, wi) {
  selected = { li, wi };
  renderLines();
}

// ------------------------------------------------------------ Aenderungen

function changed() {
  // Zeilen und Woerter nach Startzeit sortiert halten, Auswahl dabei mitnehmen
  const picked = selected ? lines[selected.li].words[selected.wi] : null;
  for (const line of lines) line.words.sort((a, b) => a.start - b.start);
  lines = lines.filter((line) => line.words.length > 0);
  lines.sort((a, b) => a.words[0].start - b.words[0].start);
  selected = null;
  if (picked) {
    lines.forEach((line, li) => {
      const wi = line.words.indexOf(picked);
      if (wi >= 0) selected = { li, wi };
    });
  }
  markDirty();
  renderLines();
}

function shiftLine(li, delta) {
  if (!delta) return;
  const first = lines[li].words[0].start;
  const applied = Math.max(delta, -first); // nicht vor 0 schieben
  for (const word of lines[li].words) {
    word.start = round(word.start + applied);
    word.end = round(word.end + applied);
  }
  changed();
}

function mergeWithNext(li) {
  lines[li].words.push(...lines[li + 1].words);
  lines.splice(li + 1, 1);
  changed();
}

function deleteLine(li) {
  lines.splice(li, 1);
  selected = null;
  changed();
}

function selectedWord() {
  return selected ? lines[selected.li].words[selected.wi] : null;
}

$("w-text").addEventListener("input", (e) => {
  const word = selectedWord();
  if (!word || !e.target.value.trim()) return;
  word.text = e.target.value.trim();
  chipNodes[selected.li][selected.wi].textContent = word.text;
  markDirty();
});

function setTime(field, value) {
  const word = selectedWord();
  if (!word || !Number.isFinite(value) || value < 0) return;
  word[field] = round(value);
  if (field === "start" && word.end < word.start) word.end = round(word.start + 0.2);
  if (field === "end" && word.end < word.start) word.start = word.end;
  changed();
}
$("w-start").addEventListener("change", (e) => setTime("start", Number(e.target.value)));
$("w-end").addEventListener("change", (e) => setTime("end", Number(e.target.value)));
$("w-start-now").addEventListener("click", () => setTime("start", now()));
$("w-end-now").addEventListener("click", () => setTime("end", now()));

$("w-split").addEventListener("click", () => {
  if (!selected || selected.wi === 0) return;
  const { li, wi } = selected;
  const tail = lines[li].words.splice(wi);
  lines.splice(li + 1, 0, { words: tail });
  changed();
});

$("w-insert").addEventListener("click", () => {
  const word = selectedWord();
  if (!word) return;
  const { li, wi } = selected;
  const next = lines[li].words[wi + 1];
  const start = word.end;
  const end = next ? Math.max(start, Math.min(next.start, start + 0.3)) : start + 0.3;
  const created = { text: "neu", start: round(start), end: round(end) };
  lines[li].words.splice(wi + 1, 0, created);
  selected = { li, wi: wi + 1 };
  markDirty();
  renderLines();
  $("w-text").focus();
  $("w-text").select();
});

$("w-delete").addEventListener("click", () => {
  if (!selected) return;
  lines[selected.li].words.splice(selected.wi, 1);
  selected = null;
  changed();
});

$("w-close").addEventListener("click", () => { selected = null; renderLines(); });

$("add-line").addEventListener("click", () => {
  const start = now();
  const created = { text: "neu", start, end: round(start + 0.4) };
  lines.push({ words: [created] });
  selected = { li: lines.length - 1, wi: 0 };
  changed();
  $("w-text").focus();
  $("w-text").select();
});

for (const id of ["title", "artist"]) $(id).addEventListener("input", markDirty);

// ---------------------------------------------------------------- Speichern

async function save() {
  $("save").disabled = true;
  $("save-state").textContent = "Speichere …";
  try {
    const saved = await api(`/api/songs/${songId}/lyrics`, {
      method: "PUT",
      json: { language: documentMeta.language, source: documentMeta.source, lines },
    });
    song = await api(`/api/songs/${songId}`, {
      method: "PATCH",
      json: { title: $("title").value.trim() || song.title, artist: $("artist").value.trim() },
    });
    lines = saved.lines.map((line) => ({ words: line.words }));
    selected = null;
    dirty = false;
    $("save-state").textContent = "Gespeichert";
    $("heading").textContent = song.title;
    renderLines();
  } catch (error) {
    $("save-state").replaceChildren(h("span", { class: "error-text" }, "Speichern fehlgeschlagen: " + error.message));
    $("save").disabled = false;
  }
}
$("save").addEventListener("click", save);
window.addEventListener("beforeunload", (event) => { if (dirty) event.preventDefault(); });

// ------------------------------------------------------------ Wiedergabe

$("play").addEventListener("click", (event) => {
  // event.detail zaehlt die Klicks: Der zweite Klick eines Doppelklicks soll nicht
  // gleich wieder pausieren.
  if (event.detail > 1) return;
  engine.toggle();
});
$("with-vocals").addEventListener("change", (e) => engine.setGain("vocals", e.target.checked ? 1 : 0));
$("seek").addEventListener("input", () => { seeking = true; });
$("seek").addEventListener("change", (e) => { engine.seek(Number(e.target.value)); seeking = false; });
document.addEventListener("keydown", (event) => {
  const tag = event.target.tagName;
  if (tag === "TEXTAREA" || tag === "SELECT" || (tag === "INPUT" && !["range", "checkbox"].includes(event.target.type))) return;
  if (event.code === "Space" && !$("play").disabled) {
    event.preventDefault();
    // Gedrueckt gehaltene Taste nicht als viele Tastendruecke werten.
    if (event.repeat) return;
    // Ein fokussierter Knopf wuerde beim Loslassen der Leertaste zusaetzlich "klicken".
    if (document.activeElement instanceof HTMLButtonElement) document.activeElement.blur();
    engine.toggle();
  }
});

function tick() {
  const audioTime = engine.currentTime;
  const t = now();
  if (!seeking) $("seek").value = audioTime;
  $("time").textContent = formatTime(audioTime, true);
  $("play").textContent = engine.playing ? "❚❚" : "▶";

  let current = -1;
  for (let li = 0; li < lines.length; li += 1) {
    const words = lines[li].words;
    if (t >= words[0].start && t <= words[words.length - 1].end + 0.3) current = li;
  }
  if (current !== playingLine) {
    if (lineNodes[playingLine]) {
      lineNodes[playingLine].classList.remove("playing");
      chipNodes[playingLine].forEach((chip) => chip.classList.remove("now"));
    }
    playingLine = current;
    if (lineNodes[current]) {
      lineNodes[current].classList.add("playing");
      if (engine.playing && $("follow").checked) {
        lineNodes[current].scrollIntoView({ block: "center", behavior: "smooth" });
      }
    }
  }
  if (lineNodes[current]) {
    lines[current].words.forEach((word, wi) => {
      chipNodes[current][wi].classList.toggle("now", t >= word.start && t <= word.end);
    });
  }
  requestAnimationFrame(tick);
}

// ---------------------------------------------------------- Neu verarbeiten

async function reprocess(mode) {
  const message = $("re-message");
  message.className = "small muted";
  message.textContent = "Starte …";
  try {
    await api(`/api/songs/${songId}/reprocess`, {
      method: "POST",
      json: {
        mode, language: $("re-language").value, lyrics: $("re-lyrics").value,
        lookup: $("re-lookup").checked,
      },
    });
    dirty = false;
    location.href = "/";
  } catch (error) {
    message.className = "small error-text";
    message.textContent = error.message;
  }
}
$("re-text").addEventListener("click", () => reprocess("lyrics"));
$("re-transcribe").addEventListener("click", () => reprocess("transcribe"));
$("re-full").addEventListener("click", () => reprocess("full"));

// Beim Verlassen der Seite (z. B. "Bibliothek") den Ton sicher beenden. Manche Browser
// behalten die Seite sonst im Zwischenspeicher fuer "Zurueck" am Leben.
window.addEventListener("pagehide", () => engine.destroy());
window.addEventListener("pageshow", (event) => { if (event.persisted) location.reload(); });

// -------------------------------------------------------------------- Start

async function main() {
  if (!songId) { $("message").textContent = "Kein Song gewählt."; return; }
  try {
    song = await api(`/api/songs/${songId}`);
    document.title = `${song.title} – Editor`;
    $("heading").textContent = song.title;
    $("play-link").href = `/player?id=${songId}`;
    $("title").value = song.title;
    $("artist").value = song.artist || "";

    const lyrics = song.has_lyrics ? await api(`/api/songs/${songId}/lyrics`) : { lines: [] };
    documentMeta = { language: lyrics.language || song.language || null, source: lyrics.source || "manual" };
    lines = (lyrics.lines || []).map((line) => ({ words: line.words.map((w) => ({ ...w })) }));

    const sources = {
      "whisper+llm": "erkannt und vom LLM aufbereitet", whisper: "erkannt, unkorrigiert",
      user_lyrics: "eigener Text, ausgerichtet", lrclib: "Songtext von LRCLIB, ausgerichtet", demo: "Beispielsong", manual: "von Hand", empty: "kein Gesang erkannt",
    };
    const info = [`Sprache: ${languageName(documentMeta.language)}`, `Herkunft: ${sources[documentMeta.source] || documentMeta.source}`];
    if (lyrics.edited) info.push("im Editor geändert");
    if (song.lyrics_offset) info.push(`Text-Versatz aus dem Player: ${song.lyrics_offset.toFixed(2)} s`);
    $("info").textContent = info.join(" · ");

    for (const [code, name] of LANGUAGES) $("re-language").append(h("option", { value: code }, name));
    $("re-language").value = song.language_requested || "auto";
    $("re-lyrics").value = song.user_lyrics || "";
    $("re-lookup").checked = Boolean(song.lyrics_lookup);
    if (!song.is_demo) $("reprocess").classList.remove("hidden");

    for (const id of ["meta", "hint", "line-actions"]) $(id).classList.remove("hidden");
    $("message").textContent = lines.length ? "" : "Für diesen Song gibt es noch keinen Text.";
    renderLines();

    if (song.has_audio) {
      await engine.load({
        instrumental: `/media/${songId}/instrumental.m4a`,
        vocals: `/media/${songId}/vocals.m4a`,
      });
      $("seek").max = engine.duration;
      $("seek").disabled = false;
      $("play").disabled = false;
      requestAnimationFrame(tick);
    }
  } catch (error) {
    $("message").textContent = error.message;
    $("message").className = "error-text";
  }
}

main();
