// Gemeinsame Helfer fuer alle Seiten.

export const LANGUAGES = [
  ["auto", "Automatisch erkennen"],
  ["de", "Deutsch"], ["en", "Englisch"], ["fr", "Französisch"], ["es", "Spanisch"],
  ["it", "Italienisch"], ["pt", "Portugiesisch"], ["nl", "Niederländisch"],
  ["sv", "Schwedisch"], ["da", "Dänisch"], ["no", "Norwegisch"], ["fi", "Finnisch"],
  ["pl", "Polnisch"], ["tr", "Türkisch"], ["ru", "Russisch"], ["ja", "Japanisch"],
  ["ko", "Koreanisch"], ["zh", "Chinesisch"],
];

export function languageName(code) {
  const hit = LANGUAGES.find(([c]) => c === code);
  return hit ? hit[1] : (code || "unbekannt");
}

/** fetch mit JSON-Antwort und deutscher Fehlermeldung aus dem Feld "detail". */
export async function api(path, options = {}) {
  if (options.json !== undefined) {
    options = {
      ...options,
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      body: JSON.stringify(options.json),
    };
    delete options.json;
  }
  const response = await fetch(path, options);
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const data = await response.json();
      if (typeof data.detail === "string") message = data.detail;
      else if (Array.isArray(data.detail)) message = data.detail.map((d) => d.msg).join("; ");
    } catch { /* keine JSON-Antwort */ }
    throw new Error(message);
  }
  return response.status === 204 ? null : response.json();
}

/** Sekunden -> "m:ss" (oder "m:ss.d" mit Zehnteln). */
export function formatTime(seconds, tenths = false) {
  // in ganzen Zehnteln rechnen, damit 4.8 nicht als "4.7" erscheint (Gleitkomma)
  const total = Math.floor(Math.max(0, seconds || 0) * 10 + 1e-6);
  const minutes = Math.floor(total / 600);
  const whole = Math.floor((total % 600) / 10);
  let text = `${minutes}:${String(whole).padStart(2, "0")}`;
  if (tenths) text += "." + (total % 10);
  return text;
}

/** Kleiner DOM-Baukasten: h("div", {class: "x", onclick: fn}, kind1, "Text"). */
export function h(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "class") node.className = value;
    else if (key === "dataset") Object.assign(node.dataset, value);
    else if (key in node && key !== "list") node[key] = value;
    else node.setAttribute(key, value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

export function songIdFromUrl() {
  return new URLSearchParams(location.search).get("id");
}

/** Knopf mit Rueckfrage: erster Klick "scharf", zweiter Klick fuehrt aus. */
export function confirmButton(label, armedLabel, action, extraClass = "") {
  const button = h("button", { class: `danger ${extraClass}`, type: "button" }, label);
  let timer = null;
  button.addEventListener("click", async () => {
    if (!button.classList.contains("armed")) {
      button.classList.add("armed");
      button.textContent = armedLabel;
      timer = setTimeout(() => {
        button.classList.remove("armed");
        button.textContent = label;
      }, 3500);
      return;
    }
    clearTimeout(timer);
    button.disabled = true;
    try {
      await action();
    } finally {
      button.disabled = false;
      button.classList.remove("armed");
      button.textContent = label;
    }
  });
  return button;
}

export function debounce(fn, wait) {
  let timer = null;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), wait);
  };
}
