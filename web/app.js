// Browser client for the voice agent. Protocol: voice_agent/transport/protocol.py.
const $ = (id) => document.getElementById(id);
const HDR = 16, K_AUDIO_IN = 1, K_VIDEO_IN = 2, K_AUDIO_OUT = 3, VERSION = 1;
const FRAME_S = 0.02, RING_FRAMES = 100;        // 2 s resend buffer
const BACKOFF_MIN = 0.1, BACKOFF_MAX = 2.0;
const MAX_SIDE = 640, JPEG_Q = 0.8;
const CAP_N = 3000;                             // capture times kept for the last 60 s of frames
const AUDIBLE = 0.01;                           // -40 dBFS: the benchmarks' "first audible" level

$("url").value = new URLSearchParams(location.search).get("ws") || "ws://localhost:8765";

const S = {
  ws: null, wantConnected: false, ready: false, sessionId: null, outRate: 24000,
  ctx: null, stream: null, worklet: null,
  nextSeq: 0, seqBase: 0, ring: [],           // absolute frame numbers; wire seq = abs - seqBase
  videoSeq: 0, vTimer: null, audioSent: 0, videoSent: 0,
  backoff: BACKOFF_MIN, retryTimer: null,
  turns: new Map(), lat: new Map(), latKeys: [],
  play: new Map(),                            // turn -> {head, sources:Set, dead, seen:Set, audible, stopAt}
  lastStart: null,                            // latest speech start {t, recv, continues}
  capT: new Float64Array(CAP_N),              // abs frame -> performance.now() when the worklet sent it
  pendingBarge: null,                         // interrupt waiting for the new speech's start time
  resp: [], barge: [],                        // measured response / barge-in stop times (ms)
  srv: [], tok: [], marks: new Map(),         // server: voice out / first token (ms); "session/turn" -> marks
};

// ---------- live timing (measured here, in the browser) ----------
// performance.now() at which stream time t (s, the wire timeline) was captured, or null
function capTime(t) {
  if (t == null) return null;
  const k = Math.floor(t / FRAME_S + 1e-6), abs = S.seqBase + k;
  if (abs < 0 || abs >= S.nextSeq || abs < S.nextSeq - CAP_N) return null;
  return S.capT[abs % CAP_N] - ((k + 1) * FRAME_S - t) * 1000; // frame k ends when it arrives
}
// performance.now() at which AudioContext time ctxT comes out of the speakers
function heardAt(ctxT) {
  const ts = S.ctx.getOutputTimestamp?.();
  if (ts && ts.performanceTime > 0) return ts.performanceTime + (ctxT - ts.contextTime) * 1000;
  return performance.now() + (ctxT - S.ctx.currentTime + (S.ctx.outputLatency || 0)) * 1000;
}
const median = (a) => { if (!a.length) return null; const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
// server timeline of a turn (ms after the end of your speech), in the order it happened
const MARK_NAMES = { FinalTranscript: "text", LLMToken: "first token", TurnConfirmed: "turn confirmed", AudioOutSent: "voice out" };
function renderSummary() {
  const f = (v) => (v == null ? "-" : v.toFixed(0)), last = (a) => (a.length ? f(a[a.length - 1]) : "-");
  const stats = (a, lim) => `median ${f(median(a))} ms · ${a.filter((v) => v < lim).length} of ${a.length} under ${lim} ms`;
  const s = S.srv, k = S.tok, r = S.resp, b = S.barge;
  $("sLast").textContent = last(s);
  $("sStats").textContent = s.length ? stats(s, 500) : "talk, then pause: the server's time shows here";
  $("tLast").textContent = last(k);
  $("tStats").textContent = k.length ? `median ${f(median(k))} ms` : "";
  const mk = [...S.marks.values()].pop();
  $("tline").textContent = mk
    ? "last turn: " + Object.keys(MARK_NAMES).filter((n) => mk[n] != null).sort((x, y) => mk[x] - mk[y])
      .map((n) => `${MARK_NAMES[n]} +${f(mk[n])}`).join(" → ") + " ms"
    : "";
  $("rStats").textContent = r.length ? `you hear the answer: last ${last(r)} ms · ${stats(r, 500)}` : "you hear the answer: -";
  $("bStats").textContent = b.length
    ? `barge-in, answer goes silent: last ${last(b)} ms · ${stats(b, 150)}`
    : "barge-in: talk over an answer (phase4 config) to measure how fast it stops";
}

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
  S.capT[abs % CAP_N] = performance.now();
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
    t = { el, h: el.children[0], u: el.children[1], a: el.children[2], endT: null, response: null, bargeIn: null, you: "", agent: "" };
    t.h.textContent = `turn ${id}`;
    S.turns.set(id, t);
  }
  return t;
}
function onEvent(m) {
  const t = turnRec(m.turn_id);
  if (m.name === "speech_started") { t.u.textContent = "listening..."; onSpeechStart(m); }
  else if (m.name === "speech_ended") { t.endT = m.stream_t_s; t.u.textContent ||= "..."; }
  else if (m.name === "transcript") { t.you = m.text; t.u.textContent = `You: ${m.text}`; }
  else if (m.name === "answer") { t.agent = m.text; t.a.textContent = `Agent: ${m.text}${m.cancelled ? " [cancelled]" : ""}`; }
  else if (m.name === "turn_ended") { if (m.cancelled) t.el.classList.add("cancelled"); t.h.textContent = `turn ${m.turn_id}${m.cancelled ? " (interrupted)" : ""}`; }
  updateLat(m.turn_id, {});
}
// the server's row for a finished turn: its times exclude the network and the browser
function onMetrics(m) {
  const st = m.stages_ms || {}, mk = m.marks_ms || {}, key = `${S.sessionId}/${m.turn_id}`;
  const first = !S.marks.has(key); // one row per turn; a reconnect starts new turn ids
  S.marks.set(key, mk);
  const tok = mk.LLMToken ?? null, out = st.ttfab_server ?? null;
  if (first && out != null) {
    S.srv.push(out);
    if (tok != null) S.tok.push(tok);
    log(`turn ${m.turn_id}: server: first token ${tok == null ? "-" : tok.toFixed(0)} ms, voice out ${out.toFixed(0)} ms after you stopped`);
  }
  updateLat(m.turn_id, { ttfab_server: out, token_at: tok, ...st });
  renderSummary();
}
function updateLat(turn, stages) {
  const row = S.lat.get(turn) || { client: {} };
  for (const [k, v] of Object.entries(stages)) if (v != null || !(k in row)) row[k] = v; // keep numbers
  S.lat.set(turn, row);
  for (const k of Object.keys(stages)) if (!S.latKeys.includes(k)) S.latKeys.push(k);
  renderLat();
}
// server columns first (no network): voice out and first token, then the server's stage
// durations; the browser's own measurements (network and playback included) come last
const SERVER_COLS = { ttfab_server: "voice out (server)", token_at: "first token (server)" };
const CLIENT_COLS = { response: "you hear it (browser)", bargeIn: "barge-in stop (browser)" };
const LIMITS = { ttfab_server: 500, response: 500, bargeIn: 150 };
function renderLat() {
  const head = Object.keys(SERVER_COLS);
  const cols = [...head, ...S.latKeys.filter((k) => !head.includes(k)), ...Object.keys(CLIENT_COLS)];
  $("lat").tHead.innerHTML = `<tr><th>turn</th>${cols.map((c) => `<th>${SERVER_COLS[c] || CLIENT_COLS[c] || c}</th>`).join("")}</tr>`;
  const rows = [...S.lat.keys()].sort((a, b) => b - a).map((id) => {
    const r = S.lat.get(id), t = S.turns.get(id);
    const cell = (c) => {
      const v = c in CLIENT_COLS ? t?.[c] : r[c];
      if (typeof v !== "number") return v ?? "";
      if (!(c in LIMITS)) return v.toFixed(0);
      return `<b style="color:var(${v >= LIMITS[c] ? "--warn" : "--ok"})">${v.toFixed(0)}</b>`;
    };
    return `<tr><td>${id}</td>${cols.map((c) => `<td>${cell(c)}</td>`).join("")}</tr>`;
  });
  $("lat").tBodies[0].innerHTML = rows.join("");
}
// the user started talking: if an answer was just interrupted, that start time is the
// reference for how fast the answer stopped
function onSpeechStart(m) {
  const start = { t: m.stream_t_s, recv: performance.now(), continues: m.continues };
  const pb = S.pendingBarge;
  S.pendingBarge = null;
  if (pb && start.recv - pb.recv < 500) finishBarge(pb, start); else S.lastStart = start;
}
function finishBarge(pb, start) {
  const t = turnRec(pb.turn), onset = capTime(start.t);
  if (start.continues != null) return;
  if (!pb.heard) { t.bargeIn = "before audio"; updateLat(pb.turn, {}); return; }
  if (onset === null) return;
  t.bargeIn = pb.stopAt - onset;
  S.barge.push(t.bargeIn);
  log(`turn ${pb.turn}: answer stopped ${t.bargeIn.toFixed(0)} ms after you started talking`);
  updateLat(pb.turn, {}); renderSummary();
}
function saveResults() {
  const rows = [...S.turns.entries()].sort((a, b) => a[0] - b[0]).map(([id, t]) => ({
    turn: id, you: t.you, agent: t.agent, response_ms: t.response, barge_in_ms: t.bargeIn,
    server_stages_ms: S.lat.get(id) && Object.fromEntries(Object.entries(S.lat.get(id)).filter(([k]) => k !== "client")),
    server_marks_ms: S.marks.get(`${S.sessionId}/${id}`),
  }));
  const blob = new Blob([JSON.stringify({ saved: new Date().toISOString(), turns: rows }, null, 1)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = `live_session_${Date.now()}.json`; a.click();
  URL.revokeObjectURL(a.href);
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
  if (p.audible === undefined) {
    let i = 0; while (i < n && Math.abs(ch[i]) < AUDIBLE) i++;
    if (i < n) { // the first audible sample of the answer: when you hear it
      p.audible = heardAt(at + i / S.outRate);
      setTimeout(() => answerHeard(turn, p), Math.max(0, p.audible - performance.now()));
    }
  }
}
function answerHeard(turn, p) {
  if (p.stopAt != null && p.stopAt <= p.audible) return; // interrupted before it was heard
  const t = turnRec(turn), end = capTime(t.endT);
  t.h.textContent += "  | answer playing";
  if (end === null) return;
  t.response = p.audible - end;
  S.resp.push(t.response);
  t.h.textContent += `: ${t.response.toFixed(0)} ms after you stopped talking`;
  log(`turn ${turn}: response ${t.response.toFixed(0)} ms (your last word -> agent's first sound)`);
  updateLat(turn, {}); renderSummary();
}
function onInterrupt(m) {
  const t0 = performance.now(), p = turnPlay(m.turn_id);
  p.dead = true;
  for (const s of p.sources) { try { s.stop(); } catch {} s.disconnect(); }
  p.sources.clear();
  const dt = performance.now() - t0;
  p.stopAt = S.ctx ? heardAt(S.ctx.currentTime) : t0; // audio already in the device buffer still plays
  log(`interrupt turn ${m.turn_id} (${m.reason}): playback stopped in ${dt.toFixed(2)} ms`);
  const t = turnRec(m.turn_id); t.el.classList.add("cancelled");
  if (m.reason !== "barge_in") { t.bargeIn = "continued"; updateLat(m.turn_id, {}); return; }
  const pb = { turn: m.turn_id, stopAt: p.stopAt, heard: p.audible != null && p.audible < p.stopAt, recv: t0 };
  const ls = S.lastStart; // the new speech's start may arrive before or after the interrupt
  if (ls && t0 - ls.recv < 500) { S.lastStart = null; finishBarge(pb, ls); } else S.pendingBarge = pb;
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
$("save").onclick = saveResults;
renderSummary();
