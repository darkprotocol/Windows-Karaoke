import { LANGUAGES, api, confirmButton, formatTime, h, languageName } from "/static/common.js";

const $ = (id) => document.getElementById(id);
const form = $("upload-form");
const fileInput = $("file");
const dropzone = $("dropzone");
let chosenFile = null;
let pollTimer = null;

// ------------------------------------------------------------------ Upload

for (const [code, name] of LANGUAGES) $("language").append(h("option", { value: code }, name));

const urlInput = $("url");

/** Der Knopf ist aktiv, sobald eine Datei gewaehlt oder ein Link eingetragen ist. */
function updateSubmit() {
  const hasUrl = urlInput.value.trim() !== "";
  $("upload-button").disabled = !chosenFile && !hasUrl;
  $("upload-button").textContent = !chosenFile && hasUrl
    ? "Herunterladen und verarbeiten"
    : "Hochladen und verarbeiten";
}

function chooseFile(file) {
  chosenFile = file || null;
  $("drop-title").textContent = file ? file.name : "Audiodatei hierher ziehen oder klicken";
  $("upload-message").textContent = "";
  $("title").placeholder = file ? file.name.replace(/\.[^.]+$/, "") : "aus dem Dateinamen";
  if (file) urlInput.value = ""; // entweder Datei oder Link
  updateSubmit();
}

urlInput.addEventListener("input", () => {
  if (urlInput.value.trim() && chosenFile) {
    fileInput.value = "";
    chooseFile(null);
  }
  $("title").placeholder = urlInput.value.trim() ? "aus dem Videotitel" : "aus dem Dateinamen";
  $("upload-message").textContent = "";
  updateSubmit();
});

async function submitUrl() {
  const message = $("upload-message");
  message.classList.remove("error-text");
  message.textContent = "Sende Link …";
  $("upload-button").disabled = true;
  try {
    await api("/api/songs/url", {
      method: "POST",
      json: {
        url: urlInput.value.trim(),
        title: $("title").value,
        artist: $("artist").value,
        language: $("language").value,
        lyrics: $("lyrics").value,
        lookup: $("lookup").checked,
      },
    });
    form.reset();
    chooseFile(null);
    message.textContent = "Link angenommen. Download und Verarbeitung laufen im Hintergrund.";
    refresh();
  } catch (error) {
    message.textContent = error.message;
    message.classList.add("error-text");
    updateSubmit();
  }
}

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") { event.preventDefault(); fileInput.click(); }
});
fileInput.addEventListener("change", () => chooseFile(fileInput.files[0]));
for (const type of ["dragenter", "dragover"]) {
  dropzone.addEventListener(type, (event) => { event.preventDefault(); dropzone.classList.add("over"); });
}
for (const type of ["dragleave", "drop"]) {
  dropzone.addEventListener(type, (event) => { event.preventDefault(); dropzone.classList.remove("over"); });
}
dropzone.addEventListener("drop", (event) => chooseFile(event.dataTransfer.files[0]));

form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (!chosenFile) {
    if (urlInput.value.trim()) submitUrl();
    return;
  }
  const data = new FormData();
  data.append("file", chosenFile);
  data.append("title", $("title").value);
  data.append("artist", $("artist").value);
  data.append("language", $("language").value);
  data.append("lyrics", $("lyrics").value);
  data.append("lookup", $("lookup").checked ? "1" : "0");

  const bar = $("upload-progress");
  const message = $("upload-message");
  bar.classList.remove("hidden");
  bar.firstElementChild.style.width = "0%";
  message.classList.remove("error-text");
  message.textContent = "Lade hoch …";
  $("upload-button").disabled = true;

  // XMLHttpRequest statt fetch, weil nur hier der Upload-Fortschritt verfuegbar ist.
  const request = new XMLHttpRequest();
  request.open("POST", "/api/songs");
  request.upload.addEventListener("progress", (e) => {
    if (e.lengthComputable) bar.firstElementChild.style.width = `${(100 * e.loaded) / e.total}%`;
  });
  request.addEventListener("load", () => {
    bar.classList.add("hidden");
    if (request.status === 201) {
      form.reset();
      chooseFile(null);
      message.textContent = "Hochgeladen. Die Verarbeitung läuft im Hintergrund.";
      refresh();
    } else {
      let detail = `Fehler ${request.status}`;
      try { detail = JSON.parse(request.responseText).detail || detail; } catch { /* kein JSON */ }
      message.textContent = detail;
      message.classList.add("error-text");
      $("upload-button").disabled = false;
    }
  });
  request.addEventListener("error", () => {
    bar.classList.add("hidden");
    message.textContent = "Der Server ist nicht erreichbar.";
    message.classList.add("error-text");
    $("upload-button").disabled = false;
  });
  request.send(data);
});

// ---------------------------------------------------------------- Anzeige

const STEP_ICONS = { pending: "○", done: "✓", skipped: "–", error: "✕" };

function stepNode(step) {
  const icon = step.status === "running"
    ? h("span", { class: "spinner" })
    : h("span", { class: "icon" }, STEP_ICONS[step.status] || "○");
  const node = h("div", { class: `step ${step.status}` },
    h("div", { class: "name" }, icon, step.label,
      step.seconds !== null && step.status !== "skipped"
        ? h("span", { class: "muted", style: "font-weight:400; margin-left:auto" }, `${step.seconds.toFixed(1)} s`)
        : null),
  );
  if (step.status === "running") {
    const bar = h("div", { class: "bar" + (step.progress === null ? " indeterminate" : "") }, h("i"));
    if (step.progress !== null) bar.firstElementChild.style.width = `${Math.round(step.progress * 100)}%`;
    node.append(bar);
  }
  if (step.detail) node.append(h("div", { class: "detail" }, step.detail));
  return node;
}

function jobNode(song) {
  const job = song.job;
  let state = "Wartet";
  if (song.status === "processing") state = "Wird verarbeitet";
  else if (song.status === "error") state = "Fehlgeschlagen";
  else if (song.queue_position) state = `Wartet (Platz ${song.queue_position})`;

  const actions = h("div", { style: "display:flex; gap:8px; margin-top:12px" });
  if (song.status === "error") {
    actions.append(h("button", {
      type: "button",
      onclick: async () => {
        await api(`/api/songs/${song.id}/reprocess`, { method: "POST", json: { mode: "lyrics" } });
        refresh();
      },
    }, "Erneut versuchen"));
  }
  if (song.status !== "processing") {
    actions.append(confirmButton("Löschen", "Wirklich löschen?", async () => {
      await api(`/api/songs/${song.id}`, { method: "DELETE" });
      refresh();
    }));
  }
  return h("div", { class: "card job" },
    h("div", { class: "job-head" },
      h("h3", {}, song.title),
      h("span", { class: "muted small" }, song.original_filename),
      h("span", { class: "spacer" }),
      h("span", { class: "small " + (song.status === "error" ? "error-text" : "muted") }, state),
    ),
    h("div", { class: "steps" }, (job ? job.steps : []).map(stepNode)),
    job && job.error ? h("p", { class: "error-text small" }, job.error) : null,
    actions.childElementCount ? actions : null,
  );
}

function songNode(song) {
  const meta = [];
  if (song.artist) meta.push(song.artist);
  if (song.duration) meta.push(formatTime(song.duration));
  if (song.language) meta.push(languageName(song.language));
  const reprocessFailed = song.job && song.job.status === "error";
  return h("div", { class: "card song" },
    h("h3", {}, song.title, " ", song.is_demo ? h("span", { class: "badge" }, "Beispiel") : null),
    h("div", { class: "meta" }, meta.join(" · ") || " "),
    reprocessFailed
      ? h("p", { class: "error-text small" }, "Letzte Neuverarbeitung fehlgeschlagen: " + (song.job.error || ""))
      : null,
    h("div", { class: "actions" },
      h("a", { class: "btn primary", href: `/player?id=${song.id}` }, "▶ Singen"),
      h("a", { class: "btn", href: `/editor?id=${song.id}` }, "Bearbeiten"),
      confirmButton("Löschen", "Wirklich löschen?", async () => {
        await api(`/api/songs/${song.id}`, { method: "DELETE" });
        refresh();
      }),
    ),
  );
}

let lastSnapshot = "";

async function refresh() {
  clearTimeout(pollTimer);
  let songs = [];
  try {
    songs = await api("/api/songs");
  } catch {
    pollTimer = setTimeout(refresh, 3000);
    return;
  }
  const active = songs.filter((s) => s.status !== "done");
  const finished = songs.filter((s) => s.status === "done");

  // Nur neu zeichnen, wenn sich etwas geaendert hat (sonst springen "Wirklich löschen?"-Knoepfe zurueck).
  const snapshot = JSON.stringify(songs);
  if (snapshot !== lastSnapshot) {
    lastSnapshot = snapshot;
    $("jobs").replaceChildren(...active.map(jobNode));
    $("jobs-section").classList.toggle("hidden", active.length === 0);
    $("library").replaceChildren(...finished.map(songNode));
    $("library-empty").classList.toggle("hidden", finished.length > 0);
  }
  const busy = songs.some((s) => s.status === "queued" || s.status === "processing");
  pollTimer = setTimeout(refresh, busy ? 1000 : 5000);
}

async function showSystemInfo() {
  try {
    const status = await api("/api/status");
    $("system-info").textContent = status.llm_enabled ? `LLM: ${status.llm_model}` : "LLM abgeschaltet";
    $("url-row").classList.toggle("hidden", !status.url_download);
    $("lookup-row").classList.toggle("hidden", !status.lyrics_lookup);
    if (status.url_download) {
      $("url-hint").textContent = `Geladen wird nur die Tonspur eines einzelnen Videos (höchstens ${status.max_download_minutes} Minuten). `
        + "Bitte nur Inhalte verwenden, die du laden darfst.";
    }
    const banner = $("banner");
    if (status.fake_pipeline) {
      banner.textContent = "Testmodus ohne Modelle (KARAOKE_FAKE_PIPELINE=1): Stimmtrennung und Text sind Attrappen.";
      banner.classList.remove("hidden");
    }
  } catch { /* nur Zusatzinfo */ }
}

showSystemInfo();
refresh();
