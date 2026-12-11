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
  vision/        frame filters (diff / ssim / hist) + keyframe buffer and selection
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
filtering and multi-frame selection; `phase3.yaml` adds turn merging, streaming LLM→TTS and
prefix prewarm; `phase4.yaml` adds barge-in.

## Tests and code quality

```bash
pytest            # unit tests
ruff check .      # lint
ruff format .     # format
```

## Benchmarks and results

*TODO*: baseline vs. optimised TTFAB (p50/p90/p95 with per-stage breakdown), VAD
precision/recall, frame-filter savings vs. QA accuracy, barge-in cancellation time.

## Third-party components and licenses

See [THIRD_PARTY.md](THIRD_PARTY.md) (every library, model and dataset with its link and
license). Runtime components are MIT, BSD or Apache-2.0, with two noted exceptions used
unmodified as libraries: num2words (LGPL-2.1, approved) and the FFmpeg build bundled in the
OpenCV wheels (LGPL-2.1). No GPL code is installed (checked by `scripts/setup_env.sh`).
