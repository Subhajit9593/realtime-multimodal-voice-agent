// Browser client for the voice agent. Protocol: voice_agent/transport/protocol.py.
const $ = (id) => document.getElementById(id);
const HDR = 16, K_AUDIO_IN = 1, K_VIDEO_IN = 2, K_AUDIO_OUT = 3, VERSION = 1;
const FRAME_S = 0.02, RING_FRAMES = 100;        // 2 s resend buffer
const BACKOFF_MIN = 0.1, BACKOFF_MAX = 2.0;
const MAX_SIDE = 640, JPEG_Q = 0.8;

$("url").value = new URLSearchParams(location.search).get("ws") || "ws://localhost:8765";

const S = {
  ws: null, wantConnected: false, ready: false, sessionId: null, outRate: 24000,
  ctx: null, stream: null, worklet: null,
  nextSeq: 0, seqBase: 0, ring: [],           // absolute frame numbers; wire seq = abs - seqBase
  videoSeq: 0, vTimer: null, audioSent: 0, videoSent: 0,
  backoff: BACKOFF_MIN, retryTimer: null,
  turns: new Map(), lat: new Map(), latKeys: [],
  play: new Map(),                            // turn -> {head, sources:Set, dead, seen:Set, first}
};

const log = (m) => { const el = $("log"); el.textContent += `${new Date().toLocaleTimeString()} ${m}\n`; el.scrollTop = el.scrollHeight; };
function setStatus(text, color) { $("stext").textContent = text; $("dot").style.background = color; }
const sleepMs = (ms) => new Promise((r) => setTimeout(r, ms));

// ---------- media capture ----------
async function startMedia() {
  S.stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    video: { width: { ideal: 640 }, height: { ideal: 480 } },
  });
  $("preview").srcObject = S.stream;
  S.ctx = new AudioContext({ latencyHint: "interactive" });
  await S.ctx.resume();
  await S.ctx.audioWorklet.addModule("mic-worklet.js");
  const src = S.ctx.createMediaStreamSource(S.stream);
  S.worklet = new AudioWorkletNode(S.ctx, "mic-processor", { numberOfOutputs: 0 });
  S.worklet.port.onmessage = (e) => onMicFrame(e.data);
  src.connect(S.worklet);
  S.vTimer = setInterval(grabVideo, 100); // tick; actual rate gated by fps field
  log(`mic ${S.ctx.sampleRate} Hz -> 16000 Hz, AEC/NS/AGC on`);
}
function stopMedia() {
  clearInterval(S.vTimer);
  S.stream?.getTracks().forEach((t) => t.stop());
  S.worklet?.disconnect(); S.ctx?.close();
  S.stream = S.worklet = S.ctx = null; $("preview").srcObject = null;
  stopAllPlayback();
}

function header(kind, turn, seq, t) {
  const b = new ArrayBuffer(HDR), v = new DataView(b);
  v.setUint8(0, kind); v.setUint8(1, VERSION); v.setUint16(2, turn, true);
  v.setUint32(4, seq, true); v.setFloat64(8, t, true);
  return b;
}
function pack(kind, turn, seq, t, payload) {
  const out = new Uint8Array(HDR + payload.byteLength);
  out.set(new Uint8Array(header(kind, turn, seq, t)), 0);
  out.set(new Uint8Array(payload), HDR);
  return out;
}

let lvl = 0;
function onMicFrame(buf) {
  const abs = S.nextSeq++;
  S.ring.push({ abs, buf });
  if (S.ring.length > RING_FRAMES) S.ring.shift();
  if (abs % 5 === 0) { // meter
    const a = new Int16Array(buf); let s = 0; for (let i = 0; i < a.length; i += 4) s += a[i] * a[i];
    lvl = Math.min(1, Math.sqrt(s / (a.length / 4)) / 8000);
    $("meter").firstElementChild.style.width = `${(lvl * 100).toFixed(0)}%`;
  }
  if (S.ready) sendAudio(abs, buf);
}
function sendAudio(abs, buf) {
  if (S.ws?.readyState !== WebSocket.OPEN) return;
  S.ws.send(pack(K_AUDIO_IN, 0, abs - S.seqBase, (abs - S.seqBase) * FRAME_S, buf));
  S.audioSent++;
}

// ---------- video ----------
const cv = document.createElement("canvas"), cx = cv.getContext("2d");
let lastVideo = 0, grabbing = false;
function grabVideo() {
  const fps = Math.min(30, Math.max(0, +$("fps").value || 0));
  const now = performance.now();
  if (!fps || grabbing || !S.ready || S.ws?.readyState !== WebSocket.OPEN) return; // drop while disconnected
  if (now - lastVideo < 1000 / fps - 50) return;
  const v = $("preview"); if (!v.videoWidth) return;
  lastVideo = now;
  const sc = Math.min(1, MAX_SIDE / Math.max(v.videoWidth, v.videoHeight));
  cv.width = Math.round(v.videoWidth * sc); cv.height = Math.round(v.videoHeight * sc);
  cx.drawImage(v, 0, 0, cv.width, cv.height);
  const t = (S.nextSeq - S.seqBase) * FRAME_S; // same origin as audio seq 0
  grabbing = true;
  cv.toBlob(async (blob) => {
    grabbing = false;
    if (!blob || !S.ready || S.ws?.readyState !== WebSocket.OPEN) return;
    const payload = await blob.arrayBuffer();
    S.ws.send(pack(K_VIDEO_IN, 0, S.videoSeq++, t, payload));
    S.videoSent++;
  }, "image/jpeg", JPEG_Q);
}
setInterval(() => { $("sent").textContent = `sent: ${S.audioSent} audio / ${S.videoSent} video`; }, 500);

// ---------- connection ----------
function openSocket() {
  clearTimeout(S.retryTimer);
  const ws = new WebSocket($("url").value.trim());
  ws.binaryType = "arraybuffer";
  S.ws = ws; S.ready = false;
  setStatus(S.sessionId ? "reconnecting..." : "connecting...", "var(--warn)");
  ws.onopen = () => ws.send(JSON.stringify({
    type: "hello", version: VERSION, session_id: S.sessionId,
    audio: { sample_rate: 16000, frame_ms: 20 }, video: { codec: "jpeg" },
  }));
  ws.onmessage = (e) => (typeof e.data === "string" ? onControl(JSON.parse(e.data)) : onBinary(e.data));
  ws.onclose = () => {
    if (S.ws !== ws) return;
    S.ws = null; S.ready = false;
    if (!S.wantConnected) return;
    setStatus(`reconnecting (${S.backoff.toFixed(1)}s)...`, "var(--warn)");
    S.retryTimer = setTimeout(openSocket, S.backoff * 1000);
    S.backoff = Math.min(S.backoff * 2, BACKOFF_MAX);
  };
  ws.onerror = () => {};
}

function onReady(m) {
  S.backoff = BACKOFF_MIN;
  S.outRate = m.output?.sample_rate || 24000;
  let sendFrom;
  if (S.sessionId !== null && !m.resumed) {
    log(`session ${S.sessionId} expired; new session, seq restarts at 0`);
    S.seqBase = S.nextSeq; S.ring = []; S.videoSeq = 0; sendFrom = S.nextSeq;
  } else sendFrom = S.seqBase + m.next_audio_seq;
  if (S.sessionId === null) { S.seqBase = S.ring.length ? S.ring[0].abs : S.nextSeq; sendFrom = S.seqBase; }
  S.sessionId = m.session_id;
  $("sid").textContent = `session: ${m.session_id.slice(0, 8)}${m.resumed ? " (resumed)" : ""}`;
  S.ready = true;
  let n = 0;
  for (const f of S.ring) if (f.abs >= sendFrom) { sendAudio(f.abs, f.buf); n++; }
  if (n > 1) log(`resent ${n} buffered frames from seq ${sendFrom - S.seqBase}`);
  setStatus(`connected`, "var(--ok)");
}

function onControl(m) {
  switch (m.type) {
    case "ready": return onReady(m);
    case "event": return onEvent(m);
    case "metrics": return onMetrics(m);
    case "interrupt": return onInterrupt(m);
    case "stats": return log(`stats ${JSON.stringify(m)}`);
    case "error": log(`server error ${m.code}: ${m.message}`); if (m.code !== "busy") { setStatus(`error: ${m.code}`, "var(--bad)"); } return;
    case "shutdown": log(`server shutdown: ${m.reason}`); S.wantConnected = false; setStatus("server shut down", "var(--bad)"); return;
  }
}

// ---------- events / UI ----------
function turnRec(id) {
  let t = S.turns.get(id);
  if (!t) {
    const el = document.createElement("div"); el.className = "turn";
    el.innerHTML = `<div class="h"></div><div class="u"></div><div class="a"></div>`;
    $("turns").prepend(el);
    t = { el, h: el.children[0], u: el.children[1], a: el.children[2], tSpeechEnd: null, audioStart: null };
    t.h.textContent = `turn ${id}`;
    S.turns.set(id, t);
  }
  return t;
}
function onEvent(m) {
  const t = turnRec(m.turn_id);
  if (m.name === "speech_started") t.u.textContent = "listening...";
  else if (m.name === "speech_ended") { t.tSpeechEnd = performance.now(); t.u.textContent ||= "..."; }
  else if (m.name === "transcript") t.u.textContent = `You: ${m.text}`;
  else if (m.name === "answer") t.a.textContent = `Agent: ${m.text}${m.cancelled ? " [cancelled]" : ""}`;
  else if (m.name === "turn_ended") { if (m.cancelled) t.el.classList.add("cancelled"); t.h.textContent = `turn ${m.turn_id}${m.cancelled ? " (interrupted)" : ""}`; }
  updateLat(m.turn_id, {});
}
function onMetrics(m) { updateLat(m.turn_id, m.stages_ms || {}); }
function updateLat(turn, stages) {
  const row = S.lat.get(turn) || { client: {} };
  Object.assign(row, stages); S.lat.set(turn, row);
  for (const k of Object.keys(stages)) if (!S.latKeys.includes(k)) S.latKeys.push(k);
  renderLat();
}
function renderLat() {
  const cols = [...S.latKeys, "client_audio_start"];
  $("lat").tHead.innerHTML = `<tr><th>turn</th>${cols.map((c) => `<th>${c}</th>`).join("")}</tr>`;
  const rows = [...S.lat.keys()].sort((a, b) => b - a).map((id) => {
    const r = S.lat.get(id), t = S.turns.get(id);
    const cell = (c) => c === "client_audio_start" ? (t?.audioStart != null ? t.audioStart.toFixed(0) : "") : (typeof r[c] === "number" ? r[c].toFixed(0) : (r[c] ?? ""));
    return `<tr><td>${id}</td>${cols.map((c) => `<td>${cell(c)}</td>`).join("")}</tr>`;
  });
  $("lat").tBodies[0].innerHTML = rows.join("");
}

// ---------- playback ----------
function turnPlay(id) {
  let p = S.play.get(id);
  if (!p) { p = { head: 0, sources: new Set(), dead: false, seen: new Set() }; S.play.set(id, p); }
  return p;
}
function onBinary(buf) {
  if (buf.byteLength < HDR) return;
  const v = new DataView(buf);
  if (v.getUint8(0) !== K_AUDIO_OUT || v.getUint8(1) !== VERSION) return;
  const turn = v.getUint16(2, true), seq = v.getUint32(4, true);
  const p = turnPlay(turn);
  if (p.dead || p.seen.has(seq) || !S.ctx) return;
  p.seen.add(seq);
  const n = (buf.byteLength - HDR) >> 1;
  if (!n) return;
  const pcm = new Int16Array(buf, HDR, n); // HDR is even => aligned
  const ab = S.ctx.createBuffer(1, n, S.outRate), ch = ab.getChannelData(0);
  for (let i = 0; i < n; i++) ch[i] = pcm[i] / 32768;
  const src = S.ctx.createBufferSource(); src.buffer = ab; src.connect(S.ctx.destination);
  const now = S.ctx.currentTime;
  const at = Math.max(p.head, now + 0.03);
  src.start(at); p.head = at + ab.duration; p.sources.add(src);
  src.onended = () => p.sources.delete(src);
  if (p.first === undefined) {
    p.first = at;
    const t = turnRec(turn);
    const delay = Math.max(0, (at - now) * 1000);
    setTimeout(() => {
      const base = t.tSpeechEnd ?? null;
      t.audioStart = base !== null ? performance.now() - base : null; // ms since speech_ended received
      t.h.textContent += t.audioStart !== null ? `  | answer audio started ${t.audioStart.toFixed(0)} ms after speech_ended` : "  | answer audio started";
      updateLat(turn, {});
    }, delay);
  }
}
function onInterrupt(m) {
  const t0 = performance.now(), p = turnPlay(m.turn_id);
  p.dead = true;
  for (const s of p.sources) { try { s.stop(); } catch {} s.disconnect(); }
  p.sources.clear();
  const dt = performance.now() - t0;
  log(`interrupt turn ${m.turn_id}: playback stopped in ${dt.toFixed(2)} ms`);
  const t = turnRec(m.turn_id); t.el.classList.add("cancelled");
}
function stopAllPlayback() {
  for (const p of S.play.values()) { p.dead = true; for (const s of p.sources) { try { s.stop(); } catch {} } p.sources.clear(); }
}

// ---------- buttons ----------
$("connect").onclick = async () => {
  $("connect").disabled = true;
  try {
    if (!S.stream) await startMedia();
  } catch (e) { log(`media error: ${e.message}`); $("connect").disabled = false; return; }
  S.wantConnected = true; S.backoff = BACKOFF_MIN; S.sessionId = null;
  S.nextSeq = 0; S.seqBase = 0; S.ring = []; S.videoSeq = 0; S.audioSent = S.videoSent = 0;
  $("disconnect").disabled = false;
  openSocket();
};
$("disconnect").onclick = async () => {
  S.wantConnected = false; clearTimeout(S.retryTimer);
  if (S.ws?.readyState === WebSocket.OPEN) { S.ws.send(JSON.stringify({ type: "bye" })); await sleepMs(150); }
  S.ws?.close(); S.ws = null; S.ready = false; S.sessionId = null;
  stopMedia();
  setStatus("disconnected", "var(--mut)"); $("sid").textContent = "session: -";
  $("connect").disabled = false; $("disconnect").disabled = true;
};
window.addEventListener("pagehide", () => { if (S.ws?.readyState === WebSocket.OPEN) S.ws.send(JSON.stringify({ type: "bye" })); });
