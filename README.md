# Real-Time Multimodal Voice Agent

A streaming voice assistant that **watches** (webcam) and **listens** (microphone) over a
WebSocket, reasons with a vision-language model, and **speaks back** chunk by chunk:
VAD → streaming ASR → Qwen2.5-VL-7B-Instruct on vLLM → streaming TTS, orchestrated by our own
asyncio event bus (no agent framework, no speech-to-speech model).

Targets: time to first audio byte (TTFAB) **< 500 ms** after the user stops speaking, and
barge-in cancellation **< 150 ms**.

**Report:** [docs/report/report.pdf](docs/report/report.pdf) (6 pages) · technical report:
[docs/REPORT.md](docs/REPORT.md) · every measured run: [docs/BENCHMARKS.md](docs/BENCHMARKS.md) ·
demo video: submitted with the entry

## Results by evaluation area

| evaluation area | result (recommended configs) | details |
|---|---|---|
| **Phase 1**: transport and VAD | WebSocket with session resume: 36/36 clips answered and **0 audio frames lost or duplicated** under 0–40 ms jitter and a 1 s connection drop. VAD precision / recall **0.981 / 0.954**; end-of-turn delay p50 **285 ms** (baseline 563 ms), premature cut-offs 22.9% (baseline 52.8%) | [Phase 1](#phase-1-streaming-ingestion-and-vad) |
| **Phase 2**: visual buffering | The stream as 1 fps video, pre-filled in vLLM's prefix cache while the user speaks: **3.4k prompt tokens for 62.6%** accuracy vs 16.2k tokens for 64.3% with the full original video (4.7× fewer tokens, −1.7 points). Keyframe gate: 57% of frames dropped, 96% of them within 25 dB PSNR of a kept frame | [Phase 2](#phase-2-visual-buffering-and-token-optimisation) |
| **Phase 3**: TTFAB and accuracy | First audible answer **p50 389 ms, p90 434 ms** (`phase3.yaml`); p50 389–390 ms in all six runs of the final configurations; sequential baseline 1436 ms to the first byte. Accuracy **55.6%** on 401 Perception Test questions through the full live chain. Live browser test: spoken questions p50 402 ms, 16 of 16 under 500 ms (server) | [Phase 3](#phase-3-pipelined-streaming-inference) |
| **Phase 4**: barge-in | User speech start → agent audio stopped at the client: **p50 84–103 ms, p90 123 ms**; 70 of 71 interruptions under 150 ms; no answer audio after any interrupt | [Phase 4](#phase-4-barge-in) |
| Architecture | Every stage is an asyncio task on a typed event bus with bounded queues; ingestion, inference and output never call each other | [Architecture](#architecture) |
| Code quality and reproducibility | One-script setup and a Dockerfile, one config per phase, 138 tests, ruff and mypy clean, a per-stage latency trace for every turn, a one-command live demo | [Quick start](#quick-start), [Reproducing the results](#reproducing-the-results) |

**Measurement note.** All numbers come from a shared node with 7× RTX A6000 (vLLM on one GPU,
the speech models on a second). *Clean* turns leave out the turns (about one in five) that
overlap the node's periodic host-side GPU monitoring pause; all-turn numbers are given next to
them.

## Quick start

Tested on Rocky Linux 8.6 (glibc 2.28), NVIDIA RTX A6000, driver 570 (CUDA 12.8).

```bash
bash scripts/setup_env.sh ../envs/py311      # Python 3.11 + torch 2.11 (cu129) + vLLM 0.25.1
conda activate ../envs/py311
cp env.example.sh ../env.sh                  # keeps caches and model weights next to the repo
```

The model weights (~16 GB) are downloaded from Hugging Face on the first start.

**Live demo (webcam + microphone).** `scripts/live.sh [CONFIG]` (default `configs/phase4.yaml`,
GPUs `GPUS=0,1`) starts the vLLM server, the agent server and the browser client, and stops all
three on Ctrl-C. Forward ports 8080 and 8765 to your machine (VS Code: *Ports* tab; or
`ssh -L 8080:localhost:8080 -L 8765:localhost:8765 <node>`), open http://localhost:8080, use
headphones and press *Connect*. For every answer the page shows the server's time from your last
word to the LLM's first token and to the first answer audio sent, the time measured in the
browser (network and playback included), and the per-stage timings; *Save results* downloads
them as JSON ([web/README.md](web/README.md)).

<details><summary>Running the components separately, and the container</summary>

```bash
source ../env.sh                                   # caches and env inside the project folder
# 1. VLM server (separate process; GPU from llm.server.gpu)
python scripts/serve_vlm.py --config configs/phase3.yaml
# 2. Agent server (WebSocket, ws://127.0.0.1:8765); Ctrl-C shuts it down cleanly
python -m voice_agent.server --config configs/phase4.yaml
# 3a. Browser client: serve web/ and open http://localhost:8080 (see web/README.md)
python -m http.server 8080 --bind 127.0.0.1 --directory web
# 3b. or replay recorded clips over the network and measure (client-side TTFAB)
python benchmarks/ws_bench.py --clips ../data/clips/pt_sample --name my_run \
    [--jitter-ms 40] [--drop-at-s 5 --outage-s 1] [--barge-in-after-s 0.5]
```

Container (runs the same `scripts/setup_env.sh`, then vLLM, the agent server and the browser
client):

```bash
docker build -f docker/Dockerfile -t voice-agent .
docker run --gpus '"device=0,1"' -p 8765:8765 -p 8080:8080 -v $HOME/va-models:/models voice-agent
# vLLM + agent server (configs/phase4.yaml) + browser client on http://localhost:8080
```

`../env.sh` (sourced by the scripts) keeps every cache and model inside the project
folder; `env.example.sh` is its template.

</details>

## Architecture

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
* **Decoupling.** Ingestion (transport, VAD, ASR, frame filter), inference (turn manager, LLM)
  and output (TTS, outbox, browser playback) only exchange events. A slow consumer drops by its
  own queue's policy instead of blocking a producer, and one `Interrupt` event cancels a turn in
  every stage.

## Configs: one file per phase

Every optimisation is a flag, so each phase's config adds flags to the one before it.

| config | adds |
|---|---|
| `default.yaml` | the baseline: all flags off (500 ms of silence ends a turn; the full answer is generated before TTS) |
| `phase1.yaml` | Smart Turn end-of-turn detection, the level gate, the no-speech filter |
| `phase2.yaml` | frame filtering and multi-frame selection |
| `phase3.yaml` (recommended) | turn merging, streaming LLM→TTS, prefix prewarm, early ASR with prefix reuse, a TTS phrase cache and silence trim, speculative end of turn, the stream as chunked video with a window hold, conversation memory (last 4 turns), choice mode, the question hint |
| `phase4.yaml` | `phase3.yaml` plus barge-in |

`configs/ablation/` holds every measured step (`Qnn_*.yaml`, built with `extends:` on earlier steps);
[docs/BENCHMARKS.md](docs/BENCHMARKS.md) has the result of each.

## Phase 1: streaming ingestion and VAD

- **Transport.** One WebSocket per session. Media messages carry a 16-byte header (kind, version,
  turn id, sequence number, stream time) and 20 ms PCM, a JPEG or answer audio; control messages
  are JSON. After a drop the session lives on for 10 s; the client reconnects with back-off and
  resends from the sequence number the server names. Stream time comes from sequence numbers, so
  jitter never moves the audio timeline, and every queue is bounded.
- **VAD and end of turn.** Silero VAD (hysteresis 0.5 / 0.35), then Smart Turn v3.2 (an
  end-of-turn model) after a short silence; a −45 dBFS level gate ignores distant voices, and
  Whisper's no-speech filter drops hallucinated turns. A user who goes on speaking within 1.5 s
  continues the same turn.

| transport (`phase4.yaml`, 36 clips) | answered | frames lost / duplicated | sessions resumed |
|---|---|---|---|
| no impairment | 36/36 | 0 / 0 | – |
| 0–40 ms random delay per audio frame | 36/36 | 0 / 0 | – |
| connection killed for 1 s | 36/36 | 0 / 0 | 30 of 30 |

| VAD and end of turn (conversational test set) | turn-end delay p50 / p90 | cut-offs | false turns / min |
|---|---|---|---|
| baseline (500 ms silence) | 563 / 682 ms | 52.8% | 1.06 |
| `phase1.yaml` | **285 / 542 ms** | **22.9%** | **0.15** |

Window-level VAD precision / recall: 0.981 / 0.954. Report: [REPORT.md §3](docs/REPORT.md#3-phase-1-streaming-ingestion-and-vad).

## Phase 2: visual buffering and token optimisation

- **Change-gated keyframes** (`phase2.yaml`): a frame is kept when it differs from the last kept
  one on a 64×64 thumbnail, with a 2 s heartbeat; 4 frames over the last 8 s go to the VLM.
- **The stream as video** (`vision.input: video`, in `phase3.yaml`): the last 16–32 s at 1 fps,
  in 2 s chunks aligned to stream time. Finished chunks never change, so vLLM's prefix cache
  holds the visual tokens and pre-fills them while the user is still speaking; while a turn is
  being answered the window does not move.

| visual input (401 questions, letter answers) | prompt tokens | accuracy [95% CI] |
|---|---|---|
| reference: original video file, 2 fps | 16,176 | 64.3 [59.7, 69.0] |
| 4 change-gated keyframes over 8 s | 558 | 58.9 [53.7, 64.0] |
| **16–32 s of the stream at 1 fps (`phase3.yaml`)** | **3,421** | **62.6 [57.2, 67.9]** |

The keyframe gate keeps 43% of 16,872 frames at 0.85 ms per frame; 96% of the dropped frames are
within 25 dB PSNR of a kept one. Report: [REPORT.md §4](docs/REPORT.md#4-phase-2-visual-buffering-and-token-optimisation).

## Phase 3: pipelined streaming inference

TTFAB is measured at a client in its own process: 36 Perception Test clips (webcam-like video,
one spoken multiple-choice question each) streamed in real time over the WebSocket, from the
true end of the question to the first answer sample above −40 dBFS as it plays.

| step (36 clips, clean turns, ms) | first byte p50 / p90 | first audible p50 / p90 |
|---|---|---|
| baseline (`default.yaml`): full answer before TTS | 1436 / 1897 | – |
| Smart Turn end of turn (`phase1.yaml`) | 1256 / 1562 | – |
| + streaming LLM→TTS, prefix prewarm, a second GPU for speech | 847 / 1488 | – |
| + the stream as video, speculative end of turn (Q14) | 409 / 664 | 811 / 1069 |
| + TTS silence trim (Q16) | 409 / 565 | 429 / 585 |
| + faster TTS convolution plan, prewarm at every frame, 6 speculations (Q20) | 372 / 460 | 392 / 480 |
| **+ ASR prefix reuse, memory, window hold, choice mode, question hint (`phase3.yaml`)** | **369 / 414** | **389 / 434** |

Across runs (each run 36 clips; final configurations only):

| config | run | clean p50 / p90 | all turns p50 / p90 | audible < 500 ms |
|---|---|---|---|---|
| Q31 (choice letter by grammar) | 1 | 389 / 444 | 406 / 600 | 32 / 36 |
| Q31 | 2 | 390 / 469 | 398 / 479 | 33 / 36 |
| Q31 | 3 | 390 / 451 | 400 / 549 | 32 / 36 |
| Q32 (choice letter by token mask) | 1 | 390 / 437 | 390 / 679 | 32 / 36 |
| Q32 | 2 | 389 / 430 | 390 / 496 | 32 / 36 |
| **Q33 = `phase3.yaml` (Q32 + question hint)** | 1 | **389 / 434** | **390 / 587** | **32 / 36** |

- **How.** At 96 ms of silence the agent speculates: ASR, the LLM and the first TTS segment start
  while Smart Turn decides (at 300 ms of silence). The video is already in vLLM's prefix cache,
  so the LLM's first token takes ~60 ms, and the first two words are spoken while it still
  generates. The answer is usually ready before the decision, so the decision plus playback sets
  the floor of ~390 ms.
- **Accuracy** (401 Perception Test validation questions, offline harness with the live agent's
  inputs: Whisper's transcript of the spoken question and the stream up to its end as video):
  **55.6% [50.8, 60.0]** with choice mode, 50.9% with free answers; the reference protocol
  (whole original video, letter answer) gives 64.3%.
- **Live browser test** (webcam and microphone, one speaker, laptop over an SSH tunnel): server
  TTFAB of spoken questions p50 402 ms, max 490 ms, 16 of 16 under 500 ms; the laptop hears the
  answer ~127 ms later (network and playback).

Report: [REPORT.md §5](docs/REPORT.md#5-phase-3-pipelined-streaming-inference).

## Phase 4: barge-in

While an answer plays, the VAD confirms user speech after 64 ms (instead of 250 ms). One
`Interrupt` event then cancels the turn everywhere: the LLM stream is closed and vLLM aborts the
request, TTS stops, the outbox drops queued audio and tells the client, which drops its playback
buffer at once. The cancelled exchange is kept out of the conversation memory.

| interruption (36 clips, `ws_bench.py --barge-in-after-s T`) | measured | detect p50 | cancel p50 | **total p50 / p90 / max** | audio after the interrupt |
|---|---|---|---|---|---|
| 0.5 s into the answer | 35 | 92 ms | 11 ms | **103 / 123 / 125 ms** | 0 |
| 0.3 s into the answer | 36 | 80 ms | 11 ms | **84 / 123 / 163 ms**¹ | 0 |

¹ One of 36 took 148 ms to confirm speech instead of 80–92 ms; the other 35 stopped within
124 ms. In the live browser test, the page measured 193–199 ms from the user's first word to
silence at the speakers, network and playback included. Report:
[REPORT.md §6](docs/REPORT.md#6-phase-4-barge-in).

## Reproducing the results

Every set is built from public data by a script (nothing is redistributed):

<details><summary>Building the test data</summary>

```bash
# Perception Test sample split (official repo: sample.json, sample_videos.zip, sample_audios.zip)
# unpacked to ../data/raw/perception_test/{sample.json,videos/,audios/}; then the 36 replay clips:
python benchmarks/build_clips.py --src ../data/raw/perception_test --out ../data/clips/pt_sample
# multi-question sessions (conversation memory) from the same clips
python benchmarks/build_session_clips.py --clips ../data/clips/pt_sample --out ../data/clips/pt_sessions
# 401-question accuracy set: range reads from the official validation zips (~4.5 GB, not 110 GB)
python benchmarks/fetch_pt_subset.py --labels ../data/raw/perception_test/mc_question_valid.json \
    --out ../data/raw/perception_test/valid_subset --n-questions 400
python benchmarks/build_clips.py --src ../data/raw/perception_test/valid_subset \
    --annotations subset.json --out ../data/clips/pt_valid
# VAD / end-of-turn sets (LibriTTS + Smart Turn v3.1 test data) and the barge-in utterances
python benchmarks/build_vad_set.py --out ../data/clips/vad_eval
python benchmarks/build_bargein_set.py
```

</details>

| result | command | exported result |
|---|---|---|
| TTFAB, transport, barge-in | `scripts/run_ws_bench.sh CONFIG NAME --clips ../data/clips/pt_sample [--jitter-ms 40] [--drop-at-s 5 --outage-s 1] [--barge-in-after-s 0.5]` (vLLM server running) | `results/*_ws_*.md` |
| conversation memory | `BENCH=benchmarks/ws_session_bench.py scripts/run_ws_bench.sh CONFIG NAME --clips ../data/clips/pt_sessions` | `results/*_sessions.md`, `*_sess_*.md` |
| VAD and end of turn | `python benchmarks/vad_eval.py --sessions DIR --config configs/phase1.yaml` | `results/*_vad_eval.md`, `*_turn_eval_conv.md` |
| frame filter | `python benchmarks/frame_eval.py --clips ../data/clips/pt_sample` | `results/*_frame_eval.md` |
| accuracy (401 questions) | `python benchmarks/accuracy_eval.py run ...` (see `--help`) | `results/*_acc_*.summary.json` |
| live session | `python benchmarks/live_summary.py runs/<time>_server_live` | `results/*_server_live.md` |

`python benchmarks/report.py runs/<run>` prints a run's TTFAB percentiles, per-stage latency,
accuracy and transport counters. Each run folder keeps its resolved `config.yaml`, `server.log`
and per-turn `trace.jsonl`; `results/` holds the exported report and config of every run cited.

<details><summary>Rendering the replay demo video</summary>

`benchmarks/render_demo.py` turns a recorded benchmark session (`ws_session_bench.py --record`)
into a video with the webcam stream, the user's speech, the agent's real answer audio, captions,
a pipeline panel, the time to each answer and barge-in banners.

```bash
# a session clip with your own questions (Kokoro voice), e.g. a question spoken over the answer
python benchmarks/render_demo.py clip --base ../data/clips/pt_sessions/video_6860 \
    --out ../data/clips/demo_bargein/video_6860_bargein2 \
    --say +0.05 "What objects can you see on the table? Name as many as you can." \
    --say +1.9 "Wait. What is the person preparing? Is it a salad, a tea, or eggs?"
# record sessions through the agent server, then render
BENCH=benchmarks/ws_session_bench.py scripts/run_ws_bench.sh configs/phase4.yaml demo_rec \
    --clips <dir of session clips> --record ../demo/rec
python benchmarks/render_demo.py render --rec ../demo/rec/<session> --label "..." \
    --out ../demo/demo.avi [--ffmpeg /path/to/ffmpeg]
```

</details>

## Tests and code quality

```bash
pytest                                  # 138 unit + integration tests, no GPU needed
ruff check . && ruff format --check .   # lint and format
mypy voice_agent                        # types
```

Failure handling is tested too: a failed VLM request is answered with a short spoken apology and
the session goes on, a failed TTS segment is skipped, and broken video frames are counted
instead of stopping vision.

## Repository layout

```
voice_agent/
  core/          clock, events, bounded queues, event bus, interrupt watcher, logging
  transport/     WebSocket protocol, server (sessions, resume), Python client, replay source
  vad/           Silero VAD + endpoint state machine (turn model, merge, barge-in)
  turn/          Smart Turn v3.2 end-of-turn model driver
  asr/           Whisper small.en on CTranslate2 (+ no-speech filter, prefix reuse)
  vision/        frame filters (diff / ssim / hist), keyframe buffer and selection, video chunks
                 (prefix-cache-friendly window with hold)
  llm/           vLLM client, prompt + history, LLM stage (streaming, prefix prewarm, choice mode)
  tts/           Kokoro ONNX, clause segmenter, streaming TTS stage
  metrics/       latency tracer, VAD/turn metrics, clip judging (TurnBook)
  pipeline.py    one session's bus + stages; models loaded once per process
  server.py      the agent as a WebSocket server
  app.py         in-process replay benchmark (no network)
web/             browser client (mic + webcam + playback), plain HTML/JS
benchmarks/      ws_bench (network e2e, jitter/drop/barge-in), ws_session_bench (multi-question
                 sessions), accuracy_eval (401-question offline harness), vad_eval, report, render_demo
configs/         default.yaml (baseline) and phase1..4.yaml, ablation/ steps
scripts/         setup, vLLM launcher, benchmark runners, smoke tests
tests/           unit + integration tests (no GPU needed)
docs/            report.pdf (the 6-page report, in report/), REPORT.md (technical report),
                 BENCHMARKS.md (every measured run)
results/         readable reports + resolved configs of every run cited (scripts/export_results.py)
docker/          Dockerfile + entrypoint (untested here: no Docker on the build node)
```

## Limitations

- Latency and accuracy benchmarks replay Perception Test videos with questions spoken by a TTS
  voice; the live browser test is one speaker, one laptop and one network path.
- Smart Turn judges audio only. Spoken questions no longer wait for it (question hint), but a
  short statement can wait 0.9–1.8 s when it is unsure.
- After the first half of a question ("Where is the person?") the agent sometimes starts to
  answer; the continuation cuts that answer after ~70 ms (p50) with `phase4.yaml`.
- Use headphones with the browser client: echo cancellation with loudspeakers is not verified.
- The Docker image is not built on the development cluster (no Docker there); the setup script
  is the tested path.

## Third-party components and licenses

See [THIRD_PARTY.md](THIRD_PARTY.md) (every library, model and dataset with its link and
license). Our runtime components are MIT, BSD or Apache-2.0, with two noted exceptions used
unmodified as libraries: num2words (LGPL-2.1, accepted by the project owner; still to be confirmed
by the challenge manager) and the FFmpeg build bundled in the OpenCV wheels (LGPL-2.1). vLLM's own
dependencies add pycountry (LGPL-2.1), certifi and tqdm (MPL-2.0) and NVIDIA's CUDA wheels; see
THIRD_PARTY.md. No GPL Python package is installed or imported (checked by `scripts/setup_env.sh`).
