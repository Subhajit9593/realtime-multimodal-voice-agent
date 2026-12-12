# Real-Time Multimodal Voice Agent

A streaming voice assistant that **watches** (webcam) and **listens** (microphone), reasons
with a vision-language model, and **speaks back** chunk by chunk.

Targets: time-to-first-audio-byte (TTFAB) **< 500 ms** after the user stops speaking, and
barge-in cancellation **< 150 ms**.

> Status: Phases 0–4 implemented (see *Benchmarks and results*). Every optimisation is a
> config flag; `configs/phaseN.yaml` layer them phase by phase.

## Architecture (overview)

```
 client (mic + webcam)                                server
 ─────────────────────        ┌──────────────────────────────────────────────────────┐
  audio 16 kHz PCM  ──WS──▶   │ transport ─▶ VAD ─▶ ASR ─┐                            │
  video frames      ──WS──▶   │ transport ─▶ frame filter ─▶ keyframe buffer ─┐       │
                              │                          └─▶ turn manager ─▶ VLM (vLLM)│
  speaker  ◀──WS── audio ◀──  │ transport ◀─ TTS ◀──────────────── tokens ◀──┘        │
                              │            all stages talk only via the event bus      │
                              └──────────────────────────────────────────────────────┘
```

* **Event bus** (`voice_agent/core/bus.py`): components never call each other; they publish
  typed, timestamped events (`voice_agent/core/events.py`) and read from their own bounded
  queue with an explicit drop policy (`voice_agent/core/queues.py`).
* **Latency tracer** (`voice_agent/metrics/tracer.py`): a passive bus observer that turns event
  timestamps into per-stage latencies and p50/p90/p95 summaries.
* **What the VLM sees**: either a few keyframes picked by the frame filter, or (`vision.input: video`,
  the recommended setting) the last 16-32 s of the stream as 1 fps video, cut into 2 s chunks
  aligned to stream time so that finished chunks are pre-filled in vLLM's prefix cache while the
  user is still speaking (`voice_agent/vision/video.py`).
* **One config file** (`configs/default.yaml`), validated on load; every optimisation is a flag,
  so baseline vs. optimised runs are one `--set key=value` apart.

## Repository layout

```
voice_agent/
  core/          clock, events, bounded queues, event bus, interrupt watcher, logging
  transport/     WebSocket protocol, server (sessions, resume), Python client, replay source
  vad/           Silero VAD + endpoint state machine (turn model, merge, barge-in)
  turn/          Smart Turn v3.2 end-of-turn model driver
  asr/           Whisper small.en on CTranslate2 (+ no-speech filter)
  vision/        frame filters (diff / ssim / hist), keyframe buffer and selection, video chunks
  llm/           vLLM client, prompt + history, LLM stage (streaming, prefix prewarm)
  tts/           Kokoro ONNX, clause segmenter, streaming TTS stage
  metrics/       latency tracer, VAD/turn metrics, clip judging (TurnBook)
  pipeline.py    one session's bus + stages; models loaded once per process
  server.py      the agent as a WebSocket server
  app.py         in-process replay benchmark (no network)
web/             browser client (mic + webcam + playback), plain HTML/JS
benchmarks/      ws_bench (network e2e, jitter/drop/barge-in), vad_eval, frame_eval, report
configs/         default.yaml (baseline) and phase1..4.yaml, ablation/ steps
scripts/         setup, vLLM launcher, benchmark runners, smoke tests
tests/           unit + integration tests (no GPU needed)
```

## Setup

Tested on Rocky Linux 8.6 (glibc 2.28), NVIDIA RTX A6000, driver 570 (CUDA 12.8).

```bash
bash scripts/setup_env.sh ../envs/py311      # Python 3.11 + torch 2.11 (cu129) + vLLM 0.25.1
conda activate ../envs/py311
```

## Run

```bash
source ../env.sh                                   # caches and env inside the project folder
# 1. VLM server (separate process; GPU from llm.server.gpu)
python scripts/serve_vlm.py --config configs/phase3.yaml
# 2. Agent server (WebSocket, ws://127.0.0.1:8765); Ctrl-C shuts it down cleanly
python -m voice_agent.server --config configs/phase4.yaml
# 3a. Browser client: serve web/ and open http://localhost:8080 (see web/README.md)
python -m http.server 8080 --directory web
# 3b. or replay recorded clips over the network and measure (client-side TTFAB)
python benchmarks/ws_bench.py --clips ../data/clips/pt_sample --name my_run \
    [--jitter-ms 40] [--drop-at-s 5 --outage-s 1] [--barge-in-after-s 0.5]
```

`scripts/run_ws_bench.sh CONFIG NAME [ws_bench args]` starts the agent server, runs the
benchmark and stops the server; `scripts/run_ablations.sh CLIPS CONFIG...` chains runs.
`python benchmarks/report.py runs/<run>` prints the latency/accuracy report of a run.

Configs: `default.yaml` is the baseline (all flags off). `phase1.yaml` adds Smart Turn
end-of-turn detection, the level gate and the no-speech filter; `phase2.yaml` adds frame
filtering and multi-frame selection; `phase3.yaml` (recommended) adds turn merging, streaming
LLM→TTS, prefix prewarm, early ASR, a TTS phrase cache, speculative end of turn and the stream
as chunked video; `phase4.yaml` adds barge-in. `configs/ablation/` holds every measured step;
`configs/accuracy_server.yaml` is the vLLM server for the offline accuracy harness.

## Tests and code quality

```bash
pytest            # unit tests
ruff check .      # lint
ruff format .     # format
```

## Benchmarks and results

Full write-ups with every run directory: `../notes/phase1_results.md` (transport, VAD),
`phase2_results.md` (frames), `phase3_results.md` (latency), `phase4_results.md` (barge-in),
`accuracy_results.md` (visual-verbal accuracy). Run directories are under `runs/`.

**Setup.** One RTX A6000 for vLLM (Qwen2.5-VL-7B-Instruct, bf16), one for the speech models.
Latency: 36 Perception Test clips (a webcam-like video with one spoken multiple-choice question
each) streamed in real time over the WebSocket by a client in its own process
(`benchmarks/ws_bench.py`). TTFAB = true end of the user's speech → first answer audio at the
client. *Clean* turns exclude the ~2.5 s CUDA stalls of the node's 15-second GPU-monitor poll
(not ours; those turns are always reported separately).

### Latency (TTFAB, clean turns, ms)

| configuration | p50 | p90 | run dir |
|---|---|---|---|
| baseline (`default.yaml`: 500 ms silence, full answer before TTS, one GPU) | 1436 | 1897 | runs/20261212_085641_ws_baseline_quiet |
| Phase 1 (Smart Turn end of turn; Dec 11) | 1256 | 1562 | runs/20261211_190145_ws_phase1 |
| Phase 3, Dec 11 (streaming LLM→TTS, prewarm; before the CPU-quota fixes) | 847 | 1488 | runs/20261211_200108_ws_b_phase3 |
| 4 keyframes + all latency flags (Q5b) | 316 | 508 | runs/20261212_043606_ws_Q5b_omp1 |
| **Phase 3 recommended (`phase3.yaml`: video input + speculation)** | **409** | **664** | runs/20261212_071338_ws_Q14_fps1 |
| same, second run | 410 | 561 | runs/20261212_073436_ws_phase3_final |

Per stage (phase3.yaml, p50): speculative end of turn 135, ASR 38, LLM first token 91, first audio
chunk 45, real end-of-turn decision 329 → server TTFAB 401 ms.

### Barge-in (`phase4.yaml`)

User speech during an answer → agent audio stopped at the client (36 interruptions, 64 ms
confirmation): **p50 103 / p90 124 / max 143 ms** (detection 92, cancel 11 ms p50), 0 audio chunks
after the interrupt, no answer cut early (runs/20261212_075511_ws_phase4_bargein).

### Transport robustness (Phase 1)

With `phase4.yaml`, 36 clips each: **±40 ms jitter**: all answered, 0 lost or duplicated frames,
clean TTFAB 456 / 665 ms (runs/20261212_081551_ws_phase4_jitter). **Connection killed for 1 s**
(30 clips): every session resumed, 0 audio frames lost or duplicated, answers produced during the
outage delivered after the resume (runs/20261212_083612_ws_phase4_drop).

### VAD and end of turn (Phase 1, conversational test set)

| | turn-end delay p50 / p90 | cut-offs | false turns/min |
|---|---|---|---|
| baseline (500 ms silence) | 563 / 682 ms | 52.8% | 1.06 |
| Phase 1 (Smart Turn v3.2 + level gate + no-speech filter) | 285 / 542 ms | 22.9% | 0.15 |

Window-level VAD precision / recall 0.981 / 0.954 (`benchmarks/vad_eval.py`).

### Frames and tokens (Phase 2)

The frame-difference gate drops 57% of frames (96% of dropped frames stay within 25 dB PSNR of a
kept one); 4 keyframes over 8 s ≈ 560 prompt tokens. The final configuration instead sends the
last 16-32 s as 1 fps video (≈ 3.4k tokens), pre-filled in vLLM's prefix cache while the user speaks.

### Visual-verbal accuracy (401 Perception Test validation questions, offline, greedy)

| setting | accuracy [95% CI] |
|---|---|
| published, Qwen2.5-VL-7B, Perception Test **test** split (offline evaluation) | 70.5 |
| our reference run of that protocol (original videos, letter answers) | 64.3 [59.7, 69.0] |
| live input, letter answers: 4 keyframes / video (phase3.yaml) | 58.9 / 62.6 |
| live agent setting (spoken question, spoken answer): 4 keyframes / video (phase3.yaml) | 50.1 / 54.1 [49.4, 58.6] |
| **the full live chain (+ Whisper's transcript of the question): 4 keyframes / video** | **49.4 / 49.1 [44.4, 53.8]** |

CIs are video-level bootstrap intervals (`benchmarks/accuracy_eval.py`). The 70.5 and the
sub-500 ms latency come from different settings: 70.5 is an offline evaluation with the whole
video and a letter answer; the live agent sees only the stream up to the end of the question
and answers in speech, which costs ~9 points by itself (`notes/accuracy_results.md`). The video
input's gain (+3-5 points with letter answers or the true question text) is not visible in the full
live chain: free spoken answers flip on ~20% of questions with small transcript differences.

## Third-party components and licenses

See [THIRD_PARTY.md](THIRD_PARTY.md) (every library, model and dataset with its link and
license). Runtime components are MIT, BSD or Apache-2.0, with two noted exceptions used
unmodified as libraries: num2words (LGPL-2.1, approved) and the FFmpeg build bundled in the
OpenCV wheels (LGPL-2.1). No GPL code is installed (checked by `scripts/setup_env.sh`).
