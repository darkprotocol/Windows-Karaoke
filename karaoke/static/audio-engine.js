// Spielt Instrumental und Gesang samplegenau synchron ueber die Web Audio API.
// Beide Spuren werden komplett dekodiert; dadurch gibt es kein Auseinanderlaufen
// und eine exakte Zeitbasis fuer die Wortmarkierung.

export class AudioEngine {
  constructor() {
    this.ctx = null;
    this.buffers = {};
    this.gains = {};
    this.sources = [];
    this.playing = false;
    this.duration = 0;
    this.onended = null;
    this._offset = 0;      // Position im Song, wenn pausiert
    this._startedAt = 0;   // ctx.currentTime beim letzten Start
    this._generation = 0;  // unterscheidet "zu Ende gespielt" von "gestoppt"
    this._closed = false;   // nach destroy()
    this._clockCtx = -1;    // zuletzt gesehener Stand der Tonausgabe-Uhr
    this._clockWall = 0;    // Systemzeit, zu der sich dieser Stand zuletzt aenderte
    this._latency = null;   // geglaettete Ausgabeverzoegerung
    this._latencyWall = 0;
    this.bridgedSeconds = 0;
    this._volume = 1;       // Gesamtlautstaerke 0..1 (Reglerstellung)
    this.master = null;
  }

  /** tracks: { name: url }. onProgress(geladen, gesamt) wird je Spur gemeldet. */
  async load(tracks, onProgress) {
    const Context = window.AudioContext || window.webkitAudioContext;
    this.ctx = new Context();
    // Gesamtlautstaerke: alle Spuren laufen ueber diesen einen Regler.
    this.master = this.ctx.createGain();
    this.master.connect(this.ctx.destination);
    this.setVolume(this._volume);
    const names = Object.keys(tracks);
    let done = 0;
    await Promise.all(names.map(async (name) => {
      const response = await fetch(tracks[name]);
      if (!response.ok) throw new Error(`Audiodatei "${name}" konnte nicht geladen werden.`);
      const data = await response.arrayBuffer();
      this.buffers[name] = await this.ctx.decodeAudioData(data);
      const gain = this.ctx.createGain();
      gain.connect(this.master);
      this.gains[name] = gain;
      done += 1;
      if (onProgress) onProgress(done, names.length);
    }));
    this.duration = Math.max(...names.map((name) => this.buffers[name].duration));
  }

  setGain(name, value) {
    if (this.gains[name]) this.gains[name].gain.value = value;
  }

  /**
   * Gesamtlautstaerke von 0 bis 1. Der Wert wird quadriert, weil das Gehoer Lautstaerke
   * nicht linear wahrnimmt: So fuehlt sich die Mitte des Reglers wie "halb so laut" an.
   */
  setVolume(fraction) {
    this._volume = Math.max(0, Math.min(1, fraction));
    if (this.master) this.master.gain.value = this._volume * this._volume;
  }

  /** Aktuelle Position im Song in Sekunden. */
  get currentTime() {
    if (!this.playing) return this._offset;
    return Math.min(this.duration, this._offset + this._elapsed());
  }

  /**
   * Sekunden seit dem letzten Start. Massgeblich ist die Uhr der Tonausgabe. Bleibt sie
   * stehen, obwohl die Ausgabe laeuft (manche Browser aktualisieren sie zeitweise nicht),
   * wird mit der Systemuhr ueberbrueckt, damit die Textanzeige nicht einfriert.
   */
  _elapsed() {
    const ctxTime = this.ctx.currentTime;
    const wall = performance.now();
    if (ctxTime !== this._clockCtx) {
      this._clockCtx = ctxTime;
      this._clockWall = wall;
    }
    let estimate = ctxTime;
    this.bridgedSeconds = 0;
    if (this.ctx.state === "running") {
      this.bridgedSeconds = (wall - this._clockWall) / 1000;
      estimate += this.bridgedSeconds;
    }
    return Math.max(0, estimate - this._startedAt);
  }

  /**
   * Position dessen, was gerade HOERBAR ist (Ausgabeverzoegerung abgezogen).
   * Die gemeldete Verzoegerung kann springen, etwa wenn sich ein Funklautsprecher
   * zuschaltet. Sie wird deshalb nur langsam nachgefuehrt (hoechstens 5 % der Zeit),
   * sonst stuende die Anzeige fuer die Dauer des Sprungs still.
   */
  get heardTime() {
    if (!this.playing) return this.currentTime;
    const reported = Math.max(0, Math.min(this.ctx.outputLatency || 0, 5));
    const wall = performance.now();
    if (this._latency === null) {
      this._latency = reported;
    } else {
      const maxStep = 0.05 * Math.max(0, wall - this._latencyWall) / 1000;
      this._latency += Math.max(-maxStep, Math.min(maxStep, reported - this._latency));
    }
    this._latencyWall = wall;
    return Math.max(0, this.currentTime - this._latency);
  }

  /** Zahlen fuer die Fehlersuche, wenn die Anzeige haengt. */
  diagnostics() {
    return {
      state: this.ctx ? this.ctx.state : "none",
      ctxTime: this.ctx ? Number(this.ctx.currentTime.toFixed(3)) : 0,
      bridged: Number((this.bridgedSeconds || 0).toFixed(3)),
      latencyReported: this.ctx ? Number((this.ctx.outputLatency || 0).toFixed(3)) : 0,
      latencyUsed: Number((this._latency || 0).toFixed(3)),
      position: Number(this.currentTime.toFixed(2)),
    };
  }

  /**
   * Startet sofort und ohne zu warten. Die Quellen werden direkt im Klick angelegt;
   * laeuft die Tonausgabe des Browsers noch nicht, beginnen sie, sobald sie laeuft.
   * Weil `playing` damit sofort gilt, kann ein zweiter Klick nie einen zweiten Start
   * ausloesen (frueher: Song lief doppelt, Pause stoppte nur eine Wiedergabe).
   */
  play() {
    if (this.playing || this._closed) return;
    if (this.ctx.state !== "running") this.ctx.resume().catch(() => {});
    if (this._offset >= this.duration - 0.05) this._offset = 0;
    this._startSources();
  }

  pause() {
    if (!this.playing) return;
    this._offset = this.currentTime;
    this._stopSources();
  }

  toggle() {
    if (this.playing) this.pause();
    else this.play();
  }

  /** Stoppt alles endgueltig, z. B. beim Verlassen der Seite. */
  destroy() {
    this._closed = true;
    if (this.playing) this._offset = this.currentTime;
    this._stopSources();
    if (this.ctx && this.ctx.state !== "closed") this.ctx.close().catch(() => {});
  }

  seek(seconds) {
    const target = Math.max(0, Math.min(this.duration, seconds));
    const wasPlaying = this.playing;
    if (wasPlaying) this._stopSources();
    this._offset = target;
    if (wasPlaying && target < this.duration - 0.05) this._startSources();
  }

  _startSources() {
    this._stopSources(); // nie zwei Wiedergaben gleichzeitig
    const generation = ++this._generation;
    this.sources = Object.keys(this.buffers).map((name) => {
      const source = this.ctx.createBufferSource();
      source.buffer = this.buffers[name];
      source.connect(this.gains[name]);
      return source;
    });
    const when = this.ctx.currentTime + 0.03;
    for (const source of this.sources) source.start(when, this._offset);
    this._startedAt = when;
    this._clockCtx = -1;
    this._clockWall = performance.now();
    this.playing = true;
    // Die laengste Spur bestimmt das Ende.
    const longest = this.sources.reduce((a, b) => (a.buffer.duration >= b.buffer.duration ? a : b));
    longest.onended = () => {
      if (generation !== this._generation || !this.playing) return;
      this._stopSources(); // auch eine kuerzere zweite Spur sicher beenden
      this._offset = this.duration;
      if (this.onended) this.onended();
    };
  }

  _stopSources() {
    this._generation += 1;
    for (const source of this.sources) {
      try { source.stop(); } catch { /* war noch nicht gestartet */ }
      source.disconnect();
    }
    this.sources = [];
    this.playing = false;
  }
}
