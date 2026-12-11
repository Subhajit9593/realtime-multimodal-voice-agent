"""Build a labelled set of real-speech sessions for VAD and end-of-turn evaluation.

Source speech: LibriTTS test-clean (CC BY 4.0): real people reading, split at sentence
boundaries, with punctuated text. Each single-sentence utterance is one user "turn".

Each session (~30 s, 16 kHz mono) looks like a user talking to the agent:

    [noise] turn 1 [gap] turn 2 [gap + distant voice] turn 3 [gap] turn 4 [noise]

* **Thinking pauses**: in half of the turns we cut the sentence at a word boundary
  (mid-phrase, where the speaker did not pause) and insert 0.5-1.2 s of silence. The
  turn is NOT over there; ending it is a premature cut-off.
* **Distant voice**: once per session, another speaker ~25 dB quieter than the user
  (someone across the room). It is speech, but not addressed to the agent.
* **Noise conditions** (12 sessions each): ``clean`` (white floor at -70 dBFS),
  ``pink10`` (pink noise 10 dB below speech), ``kitchen20`` (real kitchen recordings
  from the Perception Test videos, 20 dB below speech; may contain distant talk).

Labels come from forced alignment: wav2vec2 (torchaudio's fairseq base-960h weights)
+ CTC alignment gives word times; utterance edges are refined with the clean
waveform's energy (CTC places word ends 30-160 ms early on fading sounds).

Usage:
    python benchmarks/build_vad_set.py --out ../data/clips/vad_eval
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import logging
import re
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from voice_agent.core.logsetup import setup_logging

log = logging.getLogger("build_vad_set")
SR = 16_000
FRAME = 160  # 10 ms energy frames


@dataclass
class Utt:
    uid: str
    speaker: str
    text: str
    audio: np.ndarray  # float32, 16 kHz, clean
    words: list[tuple[str, float, float]]  # (word, start_s, end_s) from CTC alignment
    start_s: float  # refined speech start
    end_s: float  # refined speech end

    @property
    def is_question(self) -> bool:
        return _strip_quotes(self.text).endswith("?")


def _strip_quotes(text: str) -> str:
    return text.strip().strip("'\"()[] ")


def frame_db(x: np.ndarray) -> np.ndarray:
    n = len(x) // FRAME
    f = x[: n * FRAME].reshape(n, FRAME)
    return 10 * np.log10((f.astype(np.float64) ** 2).mean(axis=1) + 1e-12)


def active_level_db(x: np.ndarray) -> float:
    """Level of the speech part: mean power of frames within 30 dB of the loudest."""
    db = frame_db(x)
    loud = db[db > db.max() - 30]
    return float(10 * np.log10(np.mean(10 ** (loud / 10))))


class Aligner:
    """Word timings by CTC forced alignment with wav2vec2 (letters + apostrophe)."""

    def __init__(self, device: str) -> None:
        import torch
        import torchaudio

        self.torch = torch
        self.F = torchaudio.functional
        bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
        self.labels = bundle.get_labels()
        self.index = {c: i for i, c in enumerate(self.labels)}
        self.model = bundle.get_model().to(device).eval()
        self.device = device

    def words(self, text: str) -> list[str]:
        raw = re.sub(r"[^A-Z' ]", " ", text.upper()).split()
        return [w.strip("'") for w in raw if w.strip("'")]

    def align(self, audio: np.ndarray, text: str) -> list[tuple[str, float, float]]:
        torch = self.torch
        words = self.words(text)
        tokens = [self.index[c] for c in "|".join(words)]
        with torch.inference_mode():
            em, _ = self.model(torch.from_numpy(audio)[None].to(self.device))
            lp = torch.log_softmax(em, dim=-1)
        ali, scores = self.F.forced_align(lp, torch.tensor([tokens], device=self.device), blank=0)
        spans = self.F.merge_tokens(ali[0], scores[0].exp())
        groups: list[list] = []
        cur: list = []
        for s in spans:
            if self.labels[s.token] == "|":
                if cur:
                    groups.append(cur)
                    cur = []
            else:
                cur.append(s)
        if cur:
            groups.append(cur)
        if len(groups) != len(words):
            raise ValueError("alignment/word count mismatch")
        sec = len(audio) / em.shape[1] / SR  # seconds per CTC frame (~20 ms)
        return [(w, g[0].start * sec, g[-1].end * sec) for w, g in zip(words, groups, strict=True)]


def ctc_edges(aligner: Aligner, audio: np.ndarray) -> tuple[float, float] | None:
    """Speech edges of an untranscribed recording: first/last frame where wav2vec2 emits a
    letter (greedy CTC), ignoring isolated one-frame blips; end refined by energy."""
    torch = aligner.torch
    with torch.inference_mode():
        em, _ = aligner.model(torch.from_numpy(audio)[None].to(aligner.device))
    ids = em[0].argmax(-1).cpu().numpy()
    letters = np.flatnonzero((ids != 0) & (ids != aligner.index["|"]))
    if letters.size < 3:
        return None
    sec = len(audio) / em.shape[1] / SR
    # drop isolated spikes (noise) at either edge: keep frames with a neighbour within 0.5 s
    gaps = np.diff(letters) * sec
    keep = np.ones(letters.size, bool)
    while keep.sum() > 2 and gaps[np.flatnonzero(keep)[0]] > 0.5:
        keep[np.flatnonzero(keep)[0]] = False
    while keep.sum() > 2 and gaps[np.flatnonzero(keep)[-1] - 1] > 0.5:
        keep[np.flatnonzero(keep)[-1]] = False
    kept = letters[keep]
    start, end = kept[0] * sec, (kept[-1] + 1) * sec
    return refine_edges(audio, [("", start, end)])


def refine_edges(audio: np.ndarray, words: list[tuple[str, float, float]]) -> tuple[float, float]:
    """Speech start/end: CTC edges widened to where the clean waveform energy fades out."""
    db = frame_db(audio)
    on = np.flatnonzero(db > db.max() - 40)
    e_start, e_end = on[0] * FRAME / SR, (on[-1] + 1) * FRAME / SR
    # only trust energy near the CTC edges (avoids breaths/clicks far away)
    start = min(words[0][1], e_start) if words[0][1] - e_start < 0.3 else words[0][1]
    end = max(words[-1][2], e_end) if e_end - words[-1][2] < 0.4 else words[-1][2]
    return start, end


def load_utterances(parquet: str, aligner: Aligner, min_s: float, max_s: float) -> list[Utt]:
    import pyarrow.parquet as pq
    import torch
    import torchaudio.functional as AF

    table = pq.read_table(parquet, columns=["audio", "text_normalized", "id", "speaker_id"])
    out = []
    for row in table.to_pylist():
        with wave.open(io.BytesIO(row["audio"]["bytes"])) as w:
            sr = w.getframerate()
            x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
        dur = len(x) / sr
        text = row["text_normalized"]
        clean = _strip_quotes(text)
        # one complete sentence per turn: a sentence end *inside* the text would be a
        # legitimate place to take the turn, which would blur the cut-off metric
        if not (min_s <= dur <= max_s) or not re.search(r"[.?!]$", clean):
            continue
        if re.search(r"[.?!][\"')\]]*\s+\S", clean):
            continue
        x16 = AF.resample(torch.from_numpy(x), sr, SR).numpy()
        try:
            words = aligner.align(x16, text)
        except (ValueError, KeyError, RuntimeError):
            continue
        if len(words) < 3:
            continue
        start, end = refine_edges(x16, words)
        out.append(Utt(row["id"], row["speaker_id"], text, x16, words, start, end))
    return out


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(spec.size)
    spec[1:] /= np.sqrt(f[1:])
    spec[0] = 0
    x = np.fft.irfft(spec, n)
    return (x / np.sqrt(np.mean(x**2))).astype(np.float32)


def load_kitchen(pt_audio_dir: Path) -> np.ndarray:
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from build_clips import read_wav_mono, resample

    parts = []
    for f in sorted(pt_audio_dir.glob("*.wav")):
        x, sr = read_wav_mono(f)
        x = resample(x, sr, SR)
        parts.append(x / (np.sqrt(np.mean(x**2)) + 1e-9))  # each recording at unit RMS
    return np.concatenate(parts).astype(np.float32)


def split_point(utt: Utt, rng: np.random.Generator) -> float | None:
    """A mid-phrase word boundary (speaker did not pause there), as a time in seconds."""
    w = utt.words
    cands = [
        i
        for i in range(2, len(w) - 2)
        if 0.3 <= i / len(w) <= 0.75 and w[i][1] - w[i - 1][2] < 0.12
    ]
    if not cands:
        return None
    i = int(rng.choice(cands))
    return (w[i - 1][2] + w[i][1]) / 2


@dataclass
class TurnSpec:
    """One user turn, ready to place in a session (clean audio; times relative to it)."""

    audio: np.ndarray
    start_s: float  # speech start
    end_s: float  # speech end (the true end of the turn)
    hold: tuple[float, float] | None  # inserted thinking pause, if any
    words: list[tuple[str, float, float]] | None  # aligned words (None: not available)
    meta: dict


def libritts_turn(utt: Utt, rng: np.random.Generator, p_hold: float = 0.5) -> TurnSpec:
    """A LibriTTS sentence; in ``p_hold`` of cases cut mid-phrase with a 0.5-1.2 s pause."""
    cut = split_point(utt, rng) if rng.random() < p_hold else None
    meta = {
        "utt_id": utt.uid, "speaker": utt.speaker, "text": utt.text,
        "is_question": utt.is_question, "source": "libritts",
    }  # fmt: skip
    if cut is None:
        return TurnSpec(utt.audio, utt.start_s, utt.end_s, None, utt.words, meta)
    hold_s = float(rng.uniform(0.5, 1.2))
    c = int(cut * SR)
    audio = np.concatenate([utt.audio[:c], np.zeros(int(hold_s * SR), np.float32), utt.audio[c:]])

    def shift(t: float) -> float:
        return t + hold_s if t > cut else t

    words = [(w, shift(a), shift(b)) for w, a, b in utt.words]
    return TurnSpec(audio, utt.start_s, shift(utt.end_s), (cut, cut + hold_s), words, meta)


@dataclass
class Clip:
    """A Smart Turn test recording (conversational, agent-directed, real voice)."""

    uid: str
    complete: bool
    audio: np.ndarray  # cut to [start - 0.1 s, end + 0.2 s]
    start_s: float  # speech edges within ``audio`` (wav2vec2 letter frames + energy)
    end_s: float


def load_smartturn_clips(parquet: str, aligner: Aligner, min_s: float, max_s: float) -> list[Clip]:
    import miniaudio
    import pyarrow.parquet as pq

    table = pq.read_table(
        parquet, columns=["audio", "id", "language", "endpoint_bool", "synthetic"]
    )
    out = []
    for row in table.to_pylist():
        if row["language"] != "eng" or row["synthetic"]:
            continue
        dec = miniaudio.decode(
            row["audio"]["bytes"], output_format=miniaudio.SampleFormat.FLOAT32,
            nchannels=1, sample_rate=SR,
        )  # fmt: skip
        x = np.frombuffer(dec.samples, dtype=np.float32).copy()
        edges = ctc_edges(aligner, x)
        if edges is None or not min_s <= edges[1] - edges[0] <= max_s:
            continue
        a = max(0, int((edges[0] - 0.1) * SR))
        b = min(len(x), int((edges[1] + 0.2) * SR))
        out.append(
            Clip(
                row["id"], bool(row["endpoint_bool"]), x[a:b], edges[0] - a / SR, edges[1] - a / SR
            )
        )
    return out


def smartturn_turn(complete: Clip, incomplete: Clip | None, rng: np.random.Generator) -> TurnSpec:
    """A complete utterance, optionally preceded by an incomplete one + a thinking pause.

    The incomplete recording really stops mid-utterance, so at the pause the model hears
    a genuinely unfinished turn; the turn truly ends at the end of the complete one.
    """
    meta = {"utt_id": complete.uid, "is_question": None, "source": "smart_turn_test"}
    if incomplete is None:
        return TurnSpec(complete.audio, complete.start_s, complete.end_s, None, None, meta)
    # the unfinished prefix up to its speech end, matched in loudness to the second part
    inc = incomplete.audio[: int((incomplete.end_s + 0.03) * SR)]
    inc = inc * 10 ** ((active_level_db(complete.audio) - active_level_db(inc)) / 20)
    hold_s = float(rng.uniform(0.5, 1.2))
    h0 = incomplete.end_s
    lead = complete.audio[int(complete.start_s * SR) :]  # second part from its speech start
    audio = np.concatenate([inc, np.zeros(int((hold_s - 0.03) * SR), np.float32), lead])
    off = len(inc) / SR + hold_s - 0.03
    meta["prefix_id"] = incomplete.uid
    end = off + complete.end_s - complete.start_s
    return TurnSpec(audio, incomplete.start_s, end, (h0, h0 + hold_s), None, meta)


def build_session(
    sid: str,
    condition: str,
    turns: list[TurnSpec],
    distractor: TurnSpec,
    kitchen: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict]:
    speech = np.zeros(0, np.float32)  # the user's track (before noise)
    distant = np.zeros(0, np.float32)  # the distant-voice track
    labels: dict = {"session_id": sid, "condition": condition, "turns": [], "distractors": []}
    user_level = float(rng.uniform(-30, -22))

    def pad(n: int) -> None:
        nonlocal speech, distant
        speech = np.concatenate([speech, np.zeros(n, np.float32)])
        distant = np.concatenate([distant, np.zeros(n, np.float32)])

    pad(int(rng.uniform(1.0, 2.0) * SR))
    distractor_gap = int(rng.integers(0, len(turns) - 1))
    for k, turn in enumerate(turns):
        gain = 10 ** ((user_level + rng.uniform(-2, 2) - active_level_db(turn.audio)) / 20)
        audio = turn.audio * gain
        t0 = len(speech) / SR
        speech = np.concatenate([speech, audio])
        distant = np.concatenate([distant, np.zeros(len(audio), np.float32)])
        labels["turns"].append(
            {
                **turn.meta,
                "start_s": round(t0 + turn.start_s, 3),
                "end_s": round(t0 + turn.end_s, 3),
                "hold": [round(t0 + turn.hold[0], 3), round(t0 + turn.hold[1], 3)]
                if turn.hold
                else None,
                "level_db": round(active_level_db(audio), 1),
                "words": [(w, round(t0 + a, 3), round(t0 + b, 3)) for w, a, b in turn.words]
                if turn.words
                else None,
            }
        )
        gap = int(rng.uniform(2.5, 4.5) * SR)
        if k == distractor_gap:  # a distant voice in the middle of this gap
            d = distractor.audio
            gap = max(gap, len(d) + 2 * SR)
            dg = 10 ** ((user_level - 25 - active_level_db(d)) / 20)
            off = (gap - len(d)) // 2
            seg = np.zeros(gap, np.float32)
            seg[off : off + len(d)] = d * dg
            g0 = len(speech) / SR
            labels["distractors"].append(
                {
                    "utt_id": distractor.meta["utt_id"],
                    "start_s": round(g0 + off / SR + distractor.start_s, 3),
                    "end_s": round(g0 + off / SR + distractor.end_s, 3),
                    "level_db": round(active_level_db(d * dg), 1),
                }
            )
            speech = np.concatenate([speech, np.zeros(gap, np.float32)])
            distant = np.concatenate([distant, seg])
        elif k < len(turns) - 1:
            pad(gap)
    pad(int(2.0 * SR))

    n = len(speech)
    if condition == "clean":
        noise = rng.standard_normal(n).astype(np.float32) * 10 ** (-70 / 20)
    elif condition == "pink10":
        noise = pink_noise(n, rng) * 10 ** ((user_level - 10) / 20)
    elif condition == "kitchen20":
        off = int(rng.integers(0, len(kitchen) - n))
        noise = kitchen[off : off + n] * 10 ** ((user_level - 20) / 20)
    else:
        raise ValueError(condition)
    mix = speech + distant + noise
    peak = np.abs(mix).max()
    if peak > 0.99:
        mix *= 0.99 / peak
    labels.update(
        duration_s=round(n / SR, 3),
        user_level_db=round(user_level, 1),
        speech_intervals=speech_intervals(labels["turns"]),
    )
    return mix.astype(np.float32), labels


def speech_intervals(turns: list[dict], merge_gap_s: float = 0.3) -> list[list[float]]:
    """Reference speech regions, merging gaps shorter than ``merge_gap_s``.

    With aligned words: the words, the first/last stretched to the refined turn edges;
    gaps of 0.3 s or more (natural or inserted pauses) count as non-speech. Without
    words (real recordings with no transcript): the turn minus its inserted pause.
    """
    out: list[list[float]] = []
    for t in turns:
        if t.get("words"):
            spans = [[s, e] for _, s, e in t["words"]]
            spans[0][0] = min(spans[0][0], t["start_s"])
            spans[-1][1] = max(spans[-1][1], t["end_s"])
        elif t.get("hold"):
            spans = [[t["start_s"], t["hold"][0]], [t["hold"][1], t["end_s"]]]
        else:
            spans = [[t["start_s"], t["end_s"]]]
        for s, e in spans:
            if out and s - out[-1][1] < merge_gap_s:
                out[-1][1] = max(out[-1][1], e)
            else:
                out.append([s, e])
    return [[round(s, 3), round(e, 3)] for s, e in out]


def write_wav16(path: Path, x: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


LIBRITTS = "../models/hf/hub/datasets--mythicinfinity--libritts/snapshots/*/data/test.clean/test.clean-00000-of-00004.parquet"  # noqa: E501
SMARTTURN = "../models/hf/hub/datasets--pipecat-ai--smart-turn-data-v3.1-test/snapshots/*/data/train-0000[01]-of-00009.parquet"  # noqa: E501


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--source",
        choices=["libritts", "smartturn"],
        default="libritts",
        help="libritts: read sentences with word alignment (VAD P/R + stress test); "
        "smartturn: conversational agent-directed speech (Smart Turn v3.1 test set)",
    )
    ap.add_argument("--parquet", default=None, help="override the source shard")
    ap.add_argument("--pt-audio", type=Path, default=Path("../data/raw/perception_test/audios"))
    ap.add_argument("--sessions-per-condition", type=int, default=12)
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    setup_logging()
    import torch

    torch.set_num_threads(4)
    rng = np.random.default_rng(args.seed)
    kitchen = load_kitchen(args.pt_audio)
    n_turns = 3 * args.sessions_per_condition * args.turns

    if args.source == "libritts":
        parquet = sorted(glob.glob(args.parquet or LIBRITTS))[0]
        utts = load_utterances(parquet, Aligner(args.device), 1.5, 8.0)
        log.info("%d usable utterances (%d questions)", len(utts), sum(u.is_question for u in utts))
        short = [u for u in utts if u.end_s - u.start_s <= 3.0]
        # questions first (that is what users ask an agent), then statements
        order = [u for u in utts if u.is_question] + [u for u in utts if not u.is_question]
        pool = list(order)

        def next_turns() -> tuple[list[TurnSpec], TurnSpec]:
            chosen = [pool.pop(int(rng.integers(0, min(len(pool), 40)))) for _ in range(args.turns)]
            speakers = {t.speaker for t in chosen}
            others = [u for u in short if u.speaker not in speakers]
            d = others[int(rng.integers(0, len(others)))]
            return [libritts_turn(u, rng) for u in chosen], libritts_turn(d, rng, p_hold=0.0)

        source_desc = "LibriTTS test-clean shard 0 (CC BY 4.0), wav2vec2 CTC forced alignment"
    else:
        aligner = Aligner(args.device)
        clips = [
            c
            for parquet in sorted(glob.glob(args.parquet or SMARTTURN))
            for c in load_smartturn_clips(parquet, aligner, 0.8, 9.0)
        ]
        comp = [c for c in clips if c.complete and c.end_s - c.start_s >= 1.5]
        inc = [c for c in clips if not c.complete and c.end_s - c.start_s <= 5.0]
        log.info("%d complete + %d incomplete English real recordings", len(comp), len(inc))
        if len(comp) < n_turns + 3 * args.sessions_per_condition:
            raise SystemExit("not enough complete recordings for this many turns")
        rng.shuffle(comp)
        rng.shuffle(inc)

        def next_turns() -> tuple[list[TurnSpec], TurnSpec]:
            specs = []
            for _ in range(args.turns):
                prefix = inc.pop() if inc and rng.random() < 0.5 else None
                specs.append(smartturn_turn(comp.pop(), prefix, rng))
            # distant voice: any short recording (its words do not matter)
            pool = inc if any(c.end_s - c.start_s <= 4.0 for c in inc) else comp
            short = next(i for i, c in enumerate(pool) if c.end_s - c.start_s <= 4.0)
            return specs, smartturn_turn(pool.pop(short), None, rng)

        source_desc = "Smart Turn v3.1 test set shards 0-1 (CC BY 4.0), English, real voices"

    args.out.mkdir(parents=True, exist_ok=True)
    index = []
    for condition in ["clean", "pink10", "kitchen20"]:
        for i in range(args.sessions_per_condition):
            sid = f"{condition}_{i:02d}"
            turns, distractor = next_turns()
            mix, labels = build_session(sid, condition, turns, distractor, kitchen, rng)
            d = args.out / sid
            d.mkdir(exist_ok=True)
            write_wav16(d / "audio_16k.wav", mix)
            (d / "labels.json").write_text(json.dumps(labels, indent=1))
            index.append(
                {"session_id": sid, "condition": condition, "duration_s": labels["duration_s"]}
            )
        log.info("condition %s done (%d sessions)", condition, args.sessions_per_condition)
    meta = {
        "source": source_desc + " + Perception Test kitchen audio (CC BY 4.0) as noise",
        "seed": args.seed,
        "sessions": index,
        "total_minutes": round(sum(s["duration_s"] for s in index) / 60, 1),
    }
    (args.out / "index.json").write_text(json.dumps(meta, indent=1))
    log.info("wrote %d sessions, %.1f min, to %s", len(index), meta["total_minutes"], args.out)


if __name__ == "__main__":
    main()
