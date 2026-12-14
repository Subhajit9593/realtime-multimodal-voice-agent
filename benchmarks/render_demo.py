"""Demo video of recorded sessions: the webcam stream, what the user said, what the agent
heard and answered (with both voices), when each answer became audible, and barge-ins.

Input: sessions recorded by ``ws_session_bench.py --record DIR``, i.e. real runs of the agent
server: every message and answer-audio chunk as the client received it, with arrival times.
Output: an AVI file (MJPEG video + 16-bit PCM audio) written by the small RIFF muxer below, so
no video library is needed. ``--ffmpeg PATH`` also converts it to MP4 with an external ffmpeg
binary (a converter only, not a dependency of the agent).

The answer audio is placed as a client plays it: each chunk when it arrives or when the
previous chunk of its turn ends (as ``metrics.audible.PlaybackClock`` and the web client do),
and cut when the client receives that turn's "interrupt".

Usage:
    # 1. a session clip with your own spoken questions (Kokoro voices them, on the CPU);
    #    SPEC is "+S" (S seconds after the previous question, or after the kept part) or
    #    an absolute time in s
    python benchmarks/render_demo.py clip --base ../data/clips/pt_sessions/video_6860 \\
        --out ../data/clips/demo_bargein/video_6860_bargein \\
        --say +0.05 "Describe what the person is doing in this video." \\
        --say +2.0 "Wait. What is the person preparing? Is it a salad, a tea, or eggs?"
    # 2. record it (agent server running, e.g. with configs/phase4.yaml)
    python benchmarks/ws_session_bench.py --clips ../data/clips/demo_bargein --name demo \\
        --record ../demo/rec
    # 3. render one or more recorded sessions, one after the other
    python benchmarks/render_demo.py render --rec ../demo/rec/video_6860_bargein \\
        --label "Barge-in" --out ../demo/demo.avi [--ffmpeg /path/to/ffmpeg]
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import subprocess
import sys
import textwrap
import wave
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))

from voice_agent.metrics.audible import first_audible_sample
from voice_agent.metrics.turn_book import TurnBook
from voice_agent.transport.replay import load_clip

W, H = 1280, 720
VW, VH = 960, 540  # video box (top left); panel on the right, captions below
LEAD_S = 6.0  # rendered from this long before the first question
TITLE_S = 5.0  # title card over the first seconds of each session
END_S = 3.0  # summary card after each session
FONT_DIR = Path("/usr/share/fonts/dejavu")


# --------------------------------------------------------------------------- AVI muxer


class AviWriter:
    """Minimal AVI 1.0 writer: one MJPEG video stream and one mono 16-bit PCM stream,
    interleaved per frame, with an idx1 index (plays in VLC/ffmpeg/most players)."""

    def __init__(self, path: Path, width: int, height: int, fps: float, rate: int) -> None:
        self.f: BinaryIO = path.open("wb")
        self.width, self.height, self.fps, self.rate = width, height, fps, rate
        self.n_frames = 0
        self.n_samples = 0
        self.max_chunk = 0
        self.index: list[tuple[bytes, int, int]] = []  # (fourcc, offset from 'movi', size)
        self.header_len = len(self._header())
        self.f.write(b"\0" * self.header_len)
        self.movi_pos = self.f.tell()  # LIST size field of 'movi' at movi_pos + 4
        self.f.write(b"LIST\0\0\0\0movi")

    def _header(self) -> bytes:
        w, h, fps, rate = self.width, self.height, self.fps, self.rate
        avih = struct.pack(
            "<IIIIIIIIII16x",
            round(1e6 / fps), 0, 0, 0x10 | 0x100,  # AVIF_HASINDEX | AVIF_ISINTERLEAVED
            self.n_frames, 0, 2, self.max_chunk, w, h,
        )  # fmt: skip
        vstrh = struct.pack(
            "<4s4sIHHIIIIIIIIhhhh",
            b"vids", b"MJPG", 0, 0, 0, 0, 1000, round(fps * 1000), 0, self.n_frames,
            self.max_chunk, 0xFFFFFFFF, 0, 0, 0, w, h,
        )  # fmt: skip
        vstrf = struct.pack("<IiiHH4sIiiII", 40, w, h, 1, 24, b"MJPG", w * h * 3, 0, 0, 0, 0)
        astrh = struct.pack(
            "<4s4sIHHIIIIIIIIhhhh",
            b"auds", b"\0\0\0\0", 0, 0, 0, 0, 1, rate, 0, self.n_samples,
            rate * 2, 0xFFFFFFFF, 2, 0, 0, 0, 0,
        )  # fmt: skip
        astrf = struct.pack("<HHIIHHH", 1, 1, rate, rate * 2, 2, 16, 0)
        strl_v = _list(b"strl", _chunk(b"strh", vstrh) + _chunk(b"strf", vstrf))
        strl_a = _list(b"strl", _chunk(b"strh", astrh) + _chunk(b"strf", astrf))
        hdrl = _list(b"hdrl", _chunk(b"avih", avih) + strl_v + strl_a)
        return b"RIFF\0\0\0\0AVI " + hdrl

    def _write_chunk(self, fourcc: bytes, data: bytes) -> None:
        self.index.append((fourcc, self.f.tell() - (self.movi_pos + 8), len(data)))
        self.f.write(_chunk(fourcc, data))
        self.max_chunk = max(self.max_chunk, len(data))

    def add(self, jpeg: bytes, pcm16: np.ndarray) -> None:
        """One video frame and the audio samples that play during it."""
        self._write_chunk(b"00dc", jpeg)
        self.n_frames += 1
        if pcm16.size:
            self._write_chunk(b"01wb", pcm16.astype("<i2").tobytes())
            self.n_samples += int(pcm16.size)

    def close(self) -> None:
        end_movi = self.f.tell()
        idx = b"".join(struct.pack("<4sIII", cc, 0x10, off, n) for cc, off, n in self.index)
        self.f.write(_chunk(b"idx1", idx))
        end = self.f.tell()
        self.f.seek(0)
        header = self._header()
        assert len(header) == self.header_len
        self.f.write(header)
        self.f.seek(4)
        self.f.write(struct.pack("<I", end - 8))
        self.f.seek(self.movi_pos + 4)
        self.f.write(struct.pack("<I", end_movi - self.movi_pos - 8))
        self.f.close()


def _chunk(fourcc: bytes, data: bytes) -> bytes:
    return fourcc + struct.pack("<I", len(data)) + data + (b"\0" if len(data) % 2 else b"")


def _list(kind: bytes, data: bytes) -> bytes:
    return b"LIST" + struct.pack("<I", len(data) + 4) + kind + data


# --------------------------------------------------------------------------- recording


@dataclass
class Played:
    """A received answer-audio chunk as the client plays it (cut at the turn's interrupt)."""

    turn_id: int | None
    start_s: float
    offset: int  # first sample in the recorded PCM
    n: int  # samples played


def playback_schedule(
    chunks: list[dict[str, Any]], interrupts: dict[int, float], rate: int
) -> list[Played]:
    """Gapless per-turn playback of chunks in arrival order; nothing of a turn plays after
    the client got its interrupt."""
    head: dict[Any, float] = {}
    out = []
    for c in chunks:
        tid, n = c["turn_id"], c["n"] // 2
        start = max(c["t_s"], head.get(tid, c["t_s"]))
        head[tid] = start + n / rate
        cut = interrupts.get(tid)
        if cut is not None:
            if start >= cut:
                continue
            n = min(n, round((cut - start) * rate))
        out.append(Played(tid, start, c["offset"] // 2, n))
    return out


@dataclass
class Session:
    rec: Path
    label: str
    clip: Any
    rate: int
    rows: list[dict[str, Any]]
    events: list[dict[str, Any]]
    played: list[Played]
    pcm: np.ndarray  # recorded answer audio, int16
    interrupts: dict[int, dict[str, Any]] = field(default_factory=dict)
    answers: dict[int, str] = field(default_factory=dict)
    q_turns: list[int | None] = field(default_factory=list)
    first_audible: dict[int, float] = field(default_factory=dict)
    turn_audio: dict[int, tuple[float, float]] = field(default_factory=dict)  # played span
    sent_s: dict[int, float] = field(default_factory=dict)  # answer audio received per turn
    clip_frames: Any = None  # VideoFrames while rendering

    @property
    def questions(self) -> list[dict[str, Any]]:
        return self.clip.meta["questions"]


def load_session(rec: Path, label: str) -> Session:
    meta = json.loads((rec / "session.json").read_text())
    clip = load_clip(Path(meta["clip_dir"]))
    events = [json.loads(x) for x in (rec / "events.jsonl").read_text().splitlines() if x]
    chunks = [json.loads(x) for x in (rec / "chunks.jsonl").read_text().splitlines() if x]
    rate = int(meta["output_sample_rate"])
    interrupts: dict[int, dict[str, Any]] = {}
    for m in events:
        if m["type"] == "interrupt":
            interrupts.setdefault(m["turn_id"], m)
    played = playback_schedule(chunks, {k: v["t_s"] for k, v in interrupts.items()}, rate)
    pcm = np.frombuffer((rec / "agent_audio.pcm").read_bytes(), "<i2")
    s = Session(rec, label, clip, rate, meta["rows"], events, played, pcm, interrupts)
    for c in chunks:
        s.sent_s[c["turn_id"]] = s.sent_s.get(c["turn_id"], 0.0) + c["n"] / 2 / rate
    for m in events:
        if m["type"] == "event" and m["name"] == "answer":
            s.answers[m["turn_id"]] = m["text"]
    for q in s.questions:  # which turn answered each question (as the benchmark decides)
        book = TurnBook(q["speech_start_s"], q["speech_end_s"])
        for m in events:
            if m["type"] == "event":
                book.update(m)
        s.q_turns.append(book.q_turn)
    for p in played:
        if p.turn_id is None:
            continue
        a, b = s.turn_audio.get(p.turn_id, (p.start_s, p.start_s))
        s.turn_audio[p.turn_id] = (min(a, p.start_s), max(b, p.start_s + p.n / rate))
        if p.turn_id not in s.first_audible:
            i = first_audible_sample(s.pcm[p.offset : p.offset + p.n].tobytes())
            if i is not None:
                s.first_audible[p.turn_id] = p.start_s + i / rate
    return s


def agent_track(s: Session, t0: float, t1: float) -> np.ndarray:
    """The answer audio heard between t0 and t1 (float32 at s.rate)."""
    out = np.zeros(round((t1 - t0) * s.rate), np.float32)
    for p in s.played:
        i0 = round((p.start_s - t0) * s.rate)
        seg = s.pcm[p.offset : p.offset + p.n].astype(np.float32)
        lo, hi = max(i0, 0), min(i0 + seg.size, out.size)
        if hi > lo:
            out[lo:hi] += seg[lo - i0 : hi - i0]
    return out


def mic_track(s: Session, t0: float, t1: float) -> np.ndarray:
    """The user's microphone audio between t0 and t1, resampled to s.rate (float32)."""
    src, sr = s.clip.audio.astype(np.float32), s.clip.sample_rate
    t = t0 + np.arange(round((t1 - t0) * s.rate)) / s.rate
    return np.interp(t * sr, np.arange(src.size), src, left=0.0, right=0.0).astype(np.float32)


# --------------------------------------------------------------------------- drawing


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """DejaVu Sans if installed, else Pillow's built-in scalable font (same on any machine)."""
    path = FONT_DIR / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    try:
        return ImageFont.truetype(str(path), size)
    except OSError:
        return ImageFont.load_default(size)


F = {k: _font(*v) for k, v in {
    "s": (15,), "m": (18,), "mb": (18, True), "l": (24, True), "xl": (34, True),
}.items()}  # fmt: skip
GREEN, AMBER, RED = (80, 200, 120), (240, 180, 60), (235, 80, 70)
GREY, WHITE, TEAL = (150, 150, 150), (240, 240, 240), (90, 200, 200)


def wrap(text: str, width: int) -> list[str]:
    return textwrap.wrap(text, width) or [""]


def reveal(text: str, frac: float) -> str:
    """The first part of *text* (whole words), *frac* of it: captions follow the speech."""
    words = text.split()
    k = int(np.ceil(max(0.0, min(1.0, frac)) * len(words)))
    return " ".join(words[:k])


class VideoFrames:
    """Frames of the clip's video in time order; the last one is held after the end."""

    def __init__(self, path: Path, fps: float) -> None:
        self.cap = cv2.VideoCapture(str(path))
        self.fps, self.i, self.frame = fps, -1, np.zeros((VH, VW, 3), np.uint8)

    def at(self, t: float) -> np.ndarray:
        want = int(t * self.fps)
        while self.i < want:
            ok, bgr = self.cap.read()
            if not ok:
                break
            self.i, self.frame = self.i + 1, bgr
        return self.frame


def fit(bgr: np.ndarray) -> Image.Image:
    h, w = bgr.shape[:2]
    k = min(VW / w, VH / h)
    img = cv2.resize(bgr, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((VH, VW, 3), np.uint8)
    y, x = (VH - img.shape[0]) // 2, (VW - img.shape[1]) // 2
    canvas[y : y + img.shape[0], x : x + img.shape[1]] = img
    return Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))


def ms_color(ms: float | None) -> tuple[int, int, int]:
    return GREY if ms is None else GREEN if ms < 500 else AMBER


def draw_frame(s: Session, t: float, title: tuple[int, int] | None) -> Image.Image:
    img = Image.new("RGB", (W, H), (18, 20, 26))
    img.paste(fit(s.clip_frames.at(t)), (0, 0))
    d = ImageDraw.Draw(img, "RGBA")
    qs, rows = s.questions, s.rows

    # top-left: stream clock and what this is
    d.rectangle((0, 0, VW, 30), fill=(0, 0, 0, 150))
    d.text((10, 6), f"webcam + mic stream  t = {t:5.1f} s   |   {s.label}", font=F["s"], fill=WHITE)

    # captions: the user's words follow their speech; then what the agent heard and said
    d.rectangle((0, VH, W, H), fill=(10, 12, 16))
    cur = max((k for k, q in enumerate(qs) if q["speech_start_s"] <= t), default=None)
    y = VH + 12
    if cur is not None:
        q = qs[cur]
        span = max(q["speech_end_s"] - q["speech_start_s"], 0.1)
        said = reveal(q["spoken_question"], (t - q["speech_start_s"]) / span)
        speaking = t < q["speech_end_s"]
        tag = "YOU (speaking)" if speaking else "YOU"
        d.text((16, y), tag, font=F["mb"], fill=(120, 180, 255))
        for i, line in enumerate(wrap(said, 95)[:2]):
            d.text((190, y + 24 * i), line, font=F["m"], fill=WHITE)
        y += 54
        heard = [
            m for m in s.events
            if m["type"] == "event" and m["name"] == "transcript" and m["t_s"] <= t
            and m["t_s"] >= q["speech_start_s"]
        ]  # fmt: skip
        if heard:
            d.text((16, y), "AGENT HEARD", font=F["s"], fill=GREY)
            d.text((190, y), wrap(heard[-1]["text"], 105)[0], font=F["s"], fill=GREY)
        y += 26
    # the answer being played (or the last one)
    playing = [(tid, a, b) for tid, (a, b) in s.turn_audio.items() if a <= t]
    latest = max(playing, key=lambda p: p[1]) if playing else None
    if latest and (
        cur is None or latest[1] >= qs[cur]["speech_start_s"] - 0.5 or t < latest[2] + 3
    ):
        tid, a, b = latest
        text = s.answers.get(tid, "…")
        cut = s.interrupts.get(tid)
        # the words follow the audio; a cut answer shows only the part that was played
        frac = (t - a) / max(s.sent_s.get(tid, 0.0) if cut else b - a, 0.1)
        shown = reveal(text, frac)
        on = a <= t < b
        d.text((16, y), "AGENT (speaking)" if on else "AGENT", font=F["mb"], fill=(255, 200, 90))
        for i, line in enumerate(wrap(shown, 95)[:2]):
            d.text((190, y + 24 * i), line, font=F["m"], fill=WHITE)
        if cut is not None and t >= b:
            why = (
                "stopped: you started talking"
                if cut["reason"] == "barge_in"
                else ("cut: you were still talking (answered as one question)")
            )
            d.text((190, y + 50), f"[{why}]", font=F["s"], fill=RED)

    # right panel: live state and per-question latency
    x0 = VW + 16
    d.text((x0, 12), "Pipeline", font=F["l"], fill=WHITE)
    vad = _vad_state(s, t)
    agent_on = any(a <= t < b for a, b in s.turn_audio.values())
    for i, (name, on, col) in enumerate([
        ("VAD: user speech", vad, (120, 180, 255)),
        ("Agent speaking", agent_on, (255, 200, 90)),
    ]):  # fmt: skip
        yy = 50 + 26 * i
        d.ellipse((x0, yy + 3, x0 + 14, yy + 17), fill=col if on else (60, 60, 60))
        d.text((x0 + 24, yy), name, font=F["m"], fill=WHITE if on else GREY)
    d.text((x0, 112), "First audible answer", font=F["mb"], fill=WHITE)
    d.text((x0, 134), "after you stop talking", font=F["s"], fill=GREY)
    yy = 160
    for k, q in enumerate(qs):
        ms = heard_ms(s, k)
        if ms is None or t < q["speech_end_s"] + ms / 1000:
            continue
        d.text((x0, yy), f"Q{k + 1}", font=F["mb"], fill=WHITE)
        d.text((x0 + 44, yy), f"{ms:.0f} ms", font=F["mb"], fill=ms_color(ms))
        yy += 26
    # stage strip of the latest answered question
    done = [
        k for k, q in enumerate(qs)
        if (ms := heard_ms(s, k)) is not None and t >= q["speech_end_s"] + ms / 1000
    ]  # fmt: skip
    if done:
        _stage_strip(d, rows[done[-1]], done[-1], x0, 370)

    # flashes: the answer became audible / a barge-in stopped it
    for k, q in enumerate(qs):
        ms = heard_ms(s, k)
        if ms is None:
            continue
        t_heard = q["speech_end_s"] + ms / 1000
        if t_heard <= t < t_heard + 2.5:
            _banner(d, f"Q{k + 1}: answer heard {ms:.0f} ms after you stopped talking",
                    (30, 110, 60, 215))  # fmt: skip
    for m in s.interrupts.values():
        if m["reason"] != "barge_in" or not (m["t_s"] <= t < m["t_s"] + 3.5):
            continue
        onset = max((q["speech_start_s"] for q in qs if q["speech_start_s"] <= m["t_s"]), default=0)
        total = (m["t_s"] - onset) * 1000
        det = (m["detected_at_s"] - onset) * 1000 if m.get("detected_at_s") is not None else None
        txt = f"BARGE-IN: answer stopped {total:.0f} ms after you started talking"
        sub = (
            f"speech confirmed after {det:.0f} ms, cancel + network {total - det:.0f} ms"
            if det is not None else ""
        )  # fmt: skip
        _banner(d, txt, (150, 30, 30, 225), sub, y=VH - 120)

    if title is not None:
        _title_card(d, s, *title)
    return img


def heard_ms(s: Session, k: int) -> float | None:
    """First audible answer to question k after its end: the benchmark's value, or (for an
    answer cut by a barge-in, which the benchmark does not count) the playback model's."""
    ms = s.rows[k].get("ttfab_audible_ms") if k < len(s.rows) else None
    if ms is not None:
        return float(ms)
    tid = s.q_turns[k] if k < len(s.q_turns) else None
    if tid is None or tid not in s.first_audible:
        return None
    return (s.first_audible[tid] - s.questions[k]["speech_end_s"]) * 1000


def _vad_state(s: Session, t: float) -> bool:
    on = False
    for m in s.events:
        if m["t_s"] > t:
            break
        if m["type"] == "event" and m["name"] == "speech_started":
            on = True
        elif m["type"] == "event" and m["name"] == "speech_ended":
            on = False
    return on


def _stage_strip(d: ImageDraw.ImageDraw, r: dict[str, Any], k: int, x0: int, y0: int) -> None:
    st = r.get("stages_ms") or {}
    parts = [
        ("end of turn (guess)", st.get("endpointing"), (120, 180, 255)),
        ("ASR (Whisper)", st.get("asr"), (150, 120, 255)),
        ("LLM first token", (st.get("to_llm") or 0) + (st.get("llm_first_token") or 0), TEAL),
        ("TTS first chunk", st.get("first_tts_chunk"), (255, 200, 90)),
        ("send", st.get("send_first_audio"), (200, 200, 200)),
    ]  # fmt: skip
    if not any(v for _, v, _ in parts[1:]):
        return
    d.text((x0, y0), f"Q{k + 1} on the server (ms)", font=F["mb"], fill=WHITE)
    scale, x, y = 288 / 600, x0, y0 + 28
    for _name, v, col in parts:
        w = (v or 0) * scale
        d.rectangle((x, y, x + w, y + 16), fill=col)
        x += w
    conf = st.get("confirm")
    if conf:
        xc = x0 + conf * scale
        d.line((xc, y - 4, xc, y + 20), fill=RED, width=2)
    yy = y + 24
    for name, v, col in parts:
        if v:
            d.rectangle((x0, yy + 4, x0 + 10, yy + 14), fill=col)
            d.text((x0 + 16, yy), f"{name}: {v:.0f}", font=F["s"], fill=GREY)
            yy += 19
    if conf:
        d.text((x0, yy), f"end of turn confirmed: {conf:.0f}", font=F["s"], fill=RED)


def _banner(
    d: ImageDraw.ImageDraw, text: str, fill: tuple[int, ...], sub: str = "", y: int = 40
) -> None:
    d.rectangle((20, y, VW - 20, y + (70 if sub else 46)), fill=fill)
    d.text((36, y + 10), text, font=F["l"], fill=WHITE)
    if sub:
        d.text((36, y + 42), sub, font=F["m"], fill=WHITE)


def _title_card(d: ImageDraw.ImageDraw, s: Session, index: int, total: int) -> None:
    d.rectangle((0, 0, W, H), fill=(8, 10, 14, 225))
    m = F["m"]
    lines = [
        ("Real-time multimodal voice agent", F["xl"], WHITE),
        ("webcam + mic over WebSocket -> Silero VAD -> Smart Turn v3 -> Whisper small.en", m, GREY),
        ("-> Qwen2.5-VL-7B on vLLM (video + conversation memory) -> Kokoro-82M TTS", m, GREY),
        ("", m, GREY),
        (f"Demo {index}/{total}: {s.label}", F["l"], (255, 200, 90)),
        ("", m, GREY),
        ("What you see: a recorded benchmark session replayed through the real agent", m, WHITE),
        ("server in real time. The 'webcam' is a Perception Test video and the user's", m, WHITE),
        ("questions are synthesized speech; the agent's voice, captions and timings are", m, WHITE),
        (
            "its own output. Answer times are measured on the client, from the end of speech.",
            m,
            WHITE,
        ),
    ]
    y = 150
    for text, font, col in lines:
        d.text((80, y), text, font=font, fill=col)
        y += 46 if font is F["xl"] else 32


def end_card(s: Session) -> Image.Image:
    img = Image.new("RGB", (W, H), (12, 14, 19))
    d = ImageDraw.Draw(img, "RGBA")
    d.text((80, 90), f"{s.label}: summary", font=F["xl"], fill=WHITE)
    y = 160
    for k, (q, r) in enumerate(zip(s.questions, s.rows, strict=False)):
        ms = heard_ms(s, k)
        tid = s.q_turns[k] if k < len(s.q_turns) else None
        answer = r.get("answer") or (s.answers.get(tid) if tid is not None else None) or "-"
        if tid is not None and (s.interrupts.get(tid) or {}).get("reason") == "barge_in":
            answer += "  [cut by barge-in]"
        d.text((80, y), f"Q{k + 1}", font=F["mb"], fill=WHITE)
        d.text((130, y), wrap(q["spoken_question"], 80)[0], font=F["m"], fill=GREY)
        d.text((130, y + 26), "-> " + wrap(answer, 88)[0], font=F["m"], fill=WHITE)
        d.text((1060, y), "n/a" if ms is None else f"{ms:.0f} ms", font=F["mb"], fill=ms_color(ms))
        y += 66
    bi = [m for m in s.interrupts.values() if m["reason"] == "barge_in"]
    if bi:
        d.text(
            (80, y + 10),
            f"barge-ins: {len(bi)} (answer stopped on the client)",
            font=F["m"],
            fill=RED,
        )
    note = "times: first audible answer sample (> -40 dBFS) after the end of the question"
    d.text((80, H - 60), note, font=F["s"], fill=GREY)
    return img


# --------------------------------------------------------------------------- render


def session_span(s: Session) -> tuple[float, float]:
    qs = s.questions
    t0 = max(0.0, qs[0]["speech_start_s"] - LEAD_S)
    ends = [q["speech_end_s"] for q in qs] + [b for _, b in s.turn_audio.values()]
    return t0, max(ends) + 1.5


def frames_of(
    s: Session, fps: float, index: int, total: int
) -> Iterator[tuple[Image.Image, np.ndarray]]:
    t0, t1 = session_span(s)
    n = int((t1 - t0) * fps)
    audio = agent_track(s, t0, t1) + mic_track(s, t0, t1)
    pcm = np.clip(audio, -32768, 32767).astype(np.int16)
    s.clip_frames = VideoFrames(s.clip.video_path, s.clip.fps)
    img = None
    for i in range(n):
        t = t0 + i / fps
        a, b = round(i * s.rate / fps), round((i + 1) * s.rate / fps)
        img = draw_frame(s, t, (index, total) if t - t0 < TITLE_S else None)
        yield img, pcm[a:b]
    if img is not None:
        card = end_card(s)
        silence = np.zeros(round(s.rate / fps), np.int16)
        for _ in range(int(END_S * fps)):
            yield card, silence


def render(args: argparse.Namespace) -> None:
    labels = args.label or []
    sessions = [
        load_session(r, labels[i] if i < len(labels) else r.name) for i, r in enumerate(args.rec)
    ]
    rates = {s.rate for s in sessions}
    if len(rates) != 1:
        raise SystemExit(f"sessions with different audio rates: {rates}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    avi = AviWriter(args.out, W, H, args.fps, rates.pop())
    for k, s in enumerate(sessions):
        for img, pcm in frames_of(s, args.fps, k + 1, len(sessions)):
            rgb = np.asarray(img)
            ok, jpg = cv2.imencode(
                ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88]
            )
            assert ok
            avi.add(jpg.tobytes(), pcm)
    avi.close()
    secs = avi.n_frames / args.fps
    print(
        f"{args.out}: {avi.n_frames} frames, {secs:.1f} s, {args.out.stat().st_size / 1e6:.1f} MB"
    )
    if args.ffmpeg:
        mp4 = args.out.with_suffix(".mp4")
        cmd = [str(args.ffmpeg), "-y", "-loglevel", "error", "-i", str(args.out)]
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20"]
        cmd += ["-c:a", "aac", "-b:a", "128k", str(mp4)]
        subprocess.run(cmd, check=True)
        print(f"{mp4}: {mp4.stat().st_size / 1e6:.1f} MB")


# --------------------------------------------------------------------------- clip


def build_clip(args: argparse.Namespace) -> None:
    from build_clips import speak

    from voice_agent.config import load_config
    from voice_agent.tts.kokoro_onnx import KokoroONNX

    base = load_clip(args.base)
    meta = json.loads(json.dumps(base.meta))
    kept = meta["questions"][: args.keep]
    cut = kept[-1]["speech_end_s"] + 0.05 if kept else meta["questions"][0]["speech_start_s"] - 0.05
    a = base.audio[: int(cut * 16000)].astype(np.int16)
    cursor = kept[-1]["speech_end_s"] if kept else cut
    tts = KokoroONNX(load_config("configs/phase3.yaml", ["tts.device=cpu"]).tts)
    qs = list(kept)
    for spec, text in args.say:
        start = cursor + float(spec[1:]) if spec.startswith("+") else float(spec)
        seg = (np.clip(speak(tts, text, args.voice, 250), -1, 1) * 32767).astype("<i2")
        a = np.concatenate([a, np.zeros(max(0, int(start * 16000) - a.size), "<i2"), seg])
        end = a.size / 16000
        qs.append({
            "clip_id": f"{args.out.name}_q{len(qs)}", "question": text, "spoken_question": text,
            "options": ["(free answer)", "(none)"], "answer_id": 0, "answer": "",
            "speech_start_s": round(start, 4), "speech_end_s": round(end, 4),
        })  # fmt: skip
        cursor = end
    a = np.concatenate([a, np.zeros(8000, "<i2")])
    args.out.mkdir(parents=True, exist_ok=True)
    with wave.open(str(args.out / "audio_16k.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(a.tobytes())
    meta.update(clip_id=args.out.name, questions=qs, duration_s=round(a.size / 16000, 3))
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1))
    video = args.out / "video.mp4"
    if video.is_symlink() or video.exists():
        video.unlink()
    video.symlink_to(base.video_path.resolve())
    print([(q["clip_id"], q["speech_start_s"], q["speech_end_s"]) for q in qs])


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("clip", help="build a session clip with new spoken questions")
    c.add_argument("--base", type=Path, required=True, help="session clip to take video/audio from")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--keep", type=int, default=0, help="questions of the base clip to keep")
    c.add_argument("--say", nargs=2, action="append", required=True, metavar=("SPEC", "TEXT"))
    c.add_argument("--voice", default="am_michael")
    r = sub.add_parser("render", help="render recorded sessions to AVI (and MP4)")
    r.add_argument("--rec", type=Path, action="append", required=True)
    r.add_argument("--label", action="append", help="one per --rec")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--fps", type=float, default=15.0)
    r.add_argument("--ffmpeg", type=Path, default=None, help="external ffmpeg for an MP4 copy")
    args = ap.parse_args()
    if args.cmd == "clip":
        build_clip(args)
    else:
        if args.ffmpeg and not (args.ffmpeg.exists() or shutil.which(str(args.ffmpeg))):
            raise SystemExit(f"no ffmpeg at {args.ffmpeg}")
        render(args)


if __name__ == "__main__":
    main()
