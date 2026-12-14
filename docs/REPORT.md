# Real-Time Multimodal Voice Agent: Report

Video and microphone in, spoken answer out, over one WebSocket. Fixed architecture:
VAD → streaming ASR → Qwen2.5-VL-7B on vLLM → streaming TTS. All orchestration is our own
code; no agent framework, no speech-to-speech model.

Detailed write-ups with every run directory are in `../notes/phase{1,2,3,4}_results.md` and
`../notes/accuracy_results.md`. Run directories (`runs/…`) are relative to this repository.

---

## 1. Summary

| criterion | target | result (recommended configs) |
|---|---|---|
| TTFAB, first **audible** answer sample, clean turns (`phase3.yaml`) | < 500 ms | **p50 389 ms, p90 434 ms** (round 19, 36 clips; Q32 in rounds 18–19: 389–390 / 430–437); first byte p50 369 ms. The same pipeline with the choice grammar (Q31) in rounds 15, 17, 18: p50 389–390, p90 444–469 ms, every clean turn under 500 ms |
| TTFAB, all turns incl. the node's GPU-monitor stalls | – | p50 390–406 ms, p90 479–679 ms (Q31/Q32, rounds 15–18); audible < 500 ms in 32–33 of 36 clips |
| Baseline (sequential, `default.yaml`) | – | first byte p50 / p90 1436 / 1897 ms, so **3.9× faster** at p50 (first byte 370 ms) |
| Barge-in: user speech start → agent audio stopped at the client (`phase4.yaml`) | < 150 ms | **p50 103 / p90 123 / max 125 ms** (interruption 0.5 s into the answer); p50 84 / p90 123 ms at 0.3 s, 35 of 36 under 150 ms (one 163 ms); 0 audio chunks after the interrupt |
| Conversation context | must | last 4 turns. With the video-first prompt layout it costs nothing measurable (paired p50 +0 ms). A recall probe ("What was my first question?") is answered 5/6 with memory, 0/6 without |
| Live browser test (webcam + mic, laptop over an SSH tunnel, one speaker; §5.6) | < 500 ms | server TTFAB of spoken questions **p50 402 ms, max 490 ms, 16 of 16 under 500** (was 19 of 40 before the question hint); the laptop hears it ~127 ms later (network + playback) |
| Visual-verbal accuracy (401 Perception Test validation questions, offline, full live chain incl. Whisper) | – | **55.6%** with choice mode (`phase3.yaml`), 50.9% with free spoken answers (paired +4.7 [+0.0, +9.4]). Reference protocol (whole video, letter answer): 64.3% |
| VAD | – | window precision / recall 0.981 / 0.954; turn-end delay p50 285 ms (baseline 563 ms) |
| Transport | – | 0–40 ms random delay per audio frame (order kept) and a 1 s connection drop: 36/36 clips answered, 0 audio frames lost or duplicated |

Measurement environment: one shared node, 7× RTX A6000. vLLM runs on one GPU and the speech
models on a second. The CPU quota is 4 cores for all of our processes together (§8).

---

## 2. Architecture

```mermaid
flowchart LR
  subgraph Client["client (browser web/ or benchmarks/ws_bench.py)"]
    MIC[mic 16 kHz PCM, 20 ms frames]
    CAM[webcam JPEG frames]
    SPK[speaker, gapless playback]
  end
  subgraph Server["agent server (python -m voice_agent.server), one pipeline per session"]
    T[transport<br/>seq numbers, resume, outbox]
    BUS((event bus<br/>typed events,<br/>bounded queues))
    VAD[VAD stage<br/>Silero + endpoint FSM]
    ST[Smart Turn v3.2<br/>end-of-turn model]
    ASR[ASR stage<br/>Whisper small.en, CTranslate2]
    VIS[vision<br/>video chunks on the stream clock]
    LLM[LLM stage<br/>prefix prewarm, history, streaming]
    TTS[TTS stage<br/>Kokoro-82M ONNX, clause segments]
    TR[latency tracer<br/>passive observer]
  end
  VLLM[(vLLM server<br/>Qwen2.5-VL-7B bf16<br/>GPU 0, prefix cache)]
  MIC --> T
  CAM --> T
  T <--> BUS
  BUS <--> VAD
  VAD <--> ST
  BUS <--> ASR
  BUS <--> VIS
  BUS <--> LLM
  BUS <--> TTS
  BUS --> TR
  LLM <--> VLLM
  T --> SPK
```

**Design rules**

- **Decoupled stages.** Stages never call each other. They publish typed, timestamped events
  (`voice_agent/core/events.py`: `AudioFrame`, `VideoFrame`, `SpeechStarted`, `SpeechPaused`,
  `SpeechPreview`, `SpeechEnded`, `TurnConfirmed`, `FinalTranscript`, `LLMToken`, `TTSChunk`,
  `Interrupt`, `TurnEnded`, …) on an event bus (`core/bus.py`).
- **Bounded queues.** Each subscriber reads its own bounded queue with an explicit drop policy
  (`block`, `drop_oldest`, `drop_newest`; `core/queues.py`). A slow stage therefore drops stale
  video, never audio, and never blocks ingestion.
- **Separation of concerns.**
  - Ingestion: the transport keeps sessions, sequence numbers, resume and an outbox.
  - Inference: the VAD, ASR, LLM and TTS stages.
  - Rendering: the outbox carries audio chunks and the client plays them gaplessly.
- **Cancellation is an event.** An `Interrupt` reaches every stage through `core/interrupts.py`.
  Each stage cancels its own work for that turn, so the cancel logic is local and testable.
- **Placement.**
  - GPU 0: vLLM in its own process (OpenAI-compatible API).
  - GPU 1: Smart Turn, Whisper and Kokoro, loaded once per process.
  - Python 3.11 asyncio throughout. Blocking model calls run in worker threads.
- **Ablation by configuration.**
  - One validated config (`configs/default.yaml`, pydantic). Every optimisation is a flag, off in the baseline.
  - `configs/phase1..4.yaml` layer the flags phase by phase. `configs/ablation/*.yaml` hold every measured step as an `extends:` chain.
  - `tests/test_config_tracer.py` asserts that `phase3.yaml` and `phase4.yaml` resolve to exactly the last measured ablation steps (Q33, Q33b).

**Code size.** `voice_agent/` has 6.6k lines across `core`, `transport`, `vad`, `turn`, `asr`,
`vision`, `llm`, `tts`, `metrics`, `pipeline.py` and `server.py`.

---

## 3. Phase 1: streaming ingestion and VAD

### 3.1 Transport (WebSocket)

Each media message is a 16-byte header (kind, version, turn id, sequence number, stream time)
followed by the payload: 20 ms PCM, a JPEG, or answer audio. Control messages are JSON.

| network problem | handling |
|---|---|
| connection drop | the session (pipeline, conversation, audio position) lives on for 10 s; the client reconnects with back-off 0.1 → 2 s and resumes by session id |
| frames lost in the drop | the client keeps 2 s of audio; the server names `next_audio_seq` and the client resends from there; duplicates are dropped by sequence number |
| longer outage | missing frames become silence, so the audio timeline stays gap-free |
| jitter, bursts | stream time comes from the sequence number, not from arrival: $t_k = k \cdot 20\,\text{ms}$ |
| flood or slow consumer | message size, receive queue (TCP back-pressure), JPEG decode queue and outbox are all bounded |
| answer produced while the client is away | queued in the outbox, delivered after the resume |

Measured with `phase4.yaml` on 36 clips, client in its own process:

| condition | answered | reconnects (resumed) | audio frames resent / lost / duplicated | clean TTFAB p50 / p90 |
|---|---|---|---|---|
| none | 36/36 | 0 | 0 / 0 / 0 | 410 / 561 ms |
| 0–40 ms random delay per audio frame (order kept) | 36/36 | 0 | 0 / 0 / 0 | 456 / 665 ms |
| connection killed at 28 s, down 1 s | 36/36 | 30 (30) | 1 / 0 / 0 | 410 / 614 ms |

These runs predate the silence trim, so TTFAB here is the first byte. Transport tests
(`tests/test_transport.py`, real server and client) cover:
- resume;
- an outage longer than the buffer;
- jitter, duplicates, malformed frames and bad JPEGs;
- session expiry, and the busy limit;
- delivery after a reconnect;
- flush on interrupt;
- clean shutdown.

### 3.2 VAD and end of turn

- **VAD:** Silero with hysteresis 0.5 / 0.35 on 32 ms windows.
- **End of turn:** Smart Turn v3.2, an audio-only end-of-turn model, asked after a short silence.
- **Level gate:** voiced windows below −45 dBFS are ignored (a distant speaker).
- **No-speech filter:** Whisper's no-speech filter drops hallucinated turns.
- **Labels:** test sets labelled by forced alignment (wav2vec2): conversational speech (Smart Turn
  v3.1 test data, 26.5 min) and read speech (LibriTTS, 18.8 min). Both are mixed with noise and a
  distractor speaker.

| | precision | recall |
|---|---|---|
| window-level VAD, conversational | 0.981 | 0.954 |
| window-level VAD, read speech | 0.935 | 0.967 |

| conversational set | turn-end delay p50 / p90 / p95 | cut-offs | false turns / min |
|---|---|---|---|
| baseline (500 ms silence) | 563 / 682 / 713 ms | 52.8% | 1.06 |
| Phase 1 (Smart Turn + level gate + no-speech filter) | **285 / 542 / 616 ms** | **22.9%** | **0.15** |

**Turn merging.**
- **Problem:** a question such as "Where is the person? Is it A, B, or C?" is a complete sentence at
  the first "?", so Smart Turn may end it there. With Phase 1 alone, accuracy fell from 61% to 53%.
- **Mechanism:** `interrupt.merge_window_s` = 1.5 s. If the user goes on speaking within that
  time, the early answer is cancelled on the barge-in path and both parts are answered as one
  question.

---

## 4. Phase 2: visual buffering and token optimisation

Two visual inputs are implemented. Each is one flag (`vision.input`).

**(a) Change-gated keyframes** (`vision/`).
- **Gate:** a new frame is compared with the last *kept* keyframe on a 64×64 gray thumbnail,
  $D = \frac{1}{N}\sum_p |g_t(p) - g_k(p)|$. Keep if $D \ge 4$; a 2 s heartbeat keeps static scenes fresh.
- **Selection:** $K = 4$ frames spread over the last 8 s, under a total pixel budget.

| gate (36 clips, 16,872 frames) | frames kept | dropped frames within 25 dB PSNR of a kept one | filter cost |
|---|---|---|---|
| none | 100% | – | 0 |
| diff ≥ 4, heartbeat 2 s (`phase2.yaml`) | 43.4% | 95.7% | 0.85 ms / frame |
| diff ≥ 8 | 20.1% | 38.1% | 0.84 ms / frame |
| ssim < 0.95 | 20.3% | 39.5% | 0.94 ms / frame |

**(b) The stream as short video** (`vision.input: video`; in `phase3.yaml`). Here the frame
filtering is the sampling itself: the 15 fps webcam stream is reduced to a 1 fps grid (−93% of
the frames, each JPEG-encoded once), and the change gate of (a) is not run at all.
- **Format:** the last 16–32 s at 1 fps, cut into 2 s chunks aligned to stream time and sent through
  Qwen2.5-VL's native video path. 640×360 frames cost 299 tokens per frame pair.
- **Cacheable prefix:**
  - A finished chunk never changes.
  - The window start moves only every $S = 16$ s (`video_stride_s`).
  - So the visual tokens form a prefix that vLLM's prefix cache keeps between requests.
  - A window that slides every chunk instead recomputes all ~5k visual tokens at every boundary (median 1205 ms per recompute).
  - **Hold** (`vision.video_hold_s: 16`): from the user's speech start until their turn is
    answered the start does not move; the window grows by up to 16 s instead (≤ 25 chunks,
    prompt ≤ ~6.3k tokens), so a ~650 ms re-encode never lands on an answer (§5.3).

Compute vs retention (401 questions, letter answers, video-level bootstrap 95% intervals):

| visual input | prompt tokens | accuracy |
|---|---|---|
| reference protocol: original 1080p file, 2 fps, ≤ 24,576 video tokens | 16,176 | 64.3 [59.7, 69.0] |
| the agent's stream, whole history, 2 fps | 6,720 | 65.3 [60.7, 69.9] |
| 4 change-gated keyframes over 8 s (Phase 2) | 558 | 58.9 [53.7, 64.0] |
| 16–32 s video, 2 s chunks, 2 fps | 6,568 | 63.8 [59.0, 68.7] |
| **16–32 s video, 2 s chunks, 1 fps (`phase3.yaml`)** | **3,421** | **62.6 [57.2, 67.9]** |

- **1 fps vs 2 fps:** same accuracy (paired +0.0 [−2.8, +2.7]) with half the tokens.
- **Against the reference protocol:** 4.7× fewer tokens for −1.7 points.
- **Against keyframes:** the video form beats 4 keyframes by +3.7 points (paired, interval
  [−1.7, +9.4]). The window length is what matters: 8 s of video is no better than 4 keyframes.

---

## 5. Phase 3: pipelined streaming inference

### 5.1 Metric

$$T_\text{FAB} = t_\text{aud} - t_\text{end}, \qquad t_\text{aud} = \min\{\, t : |x(t)| > 10^{-2} \,\}\ (\approx -40\ \text{dBFS})$$

- $t_\text{end}$: the true end of the user's speech (known exactly; the questions are synthesised).
- $x(t)$: the answer audio as the client plays it, chunks back to back.
- **First byte vs first audible.** TTFAB is measured at the client over the network, so silence at
  the start of the answer is not counted as answer audio. We report the *first audible* sample;
  the first byte is reported alongside.
- **Test set.**
  - 36 Perception Test clips (8 videos), each streamed in real time with one spoken multiple-choice question.
  - Multi-question sessions for memory (§5.5).
- **Clean turns.** A turn is clean if $[t_\text{end},\, t_\text{first byte}]$ does not overlap a GPU-monitor
  poll window $[15k + 0.3,\ 15k + 3.2]$ s (wall clock). A root-owned exporter runs `nvidia-smi` every 15 s,
  which blocks CUDA in every process. All-turn numbers are always reported next to the clean ones.

### 5.2 What is on the critical path

Once the user stops speaking:

$$T_\text{FAB} \approx \max\big(t_\text{decide},\ t_\text{spec} + t_\text{ASR} + t_\text{LLM,1st} + t_\text{TTS,1st}\big) + t_\text{net+play}$$

| mechanism | flag | effect |
|---|---|---|
| Smart Turn asked after a short silence | `turn.trigger_silence_ms: 300` | end-of-turn decision ~330 ms after the speech end; it releases the held audio |
| speculative end of turn | `turn.speculative_silence_ms: 96`, threshold $P \ge 0.3$, max 6 | ASR + LLM + first TTS segment start at 96 ms of silence; the audio is held until the decision and dropped if the user goes on |
| ASR at the pause | `asr.preview_silence_ms: 64` | transcript ready when the turn ends |
| ASR prefix reuse | `asr.reuse_min_pause_ms: 150` | a question continued after ≥ 150 ms of quiet: only the new audio is transcribed, the earlier text as Whisper context (late answers: Whisper ~85 → ~20 ms) |
| prefix prewarm at every new frame | `llm.prewarm`, `llm.prewarm_every_frame` | the video is already in vLLM's prefix cache; only the question is new (LLM first token p50 ~60 ms) |
| streaming LLM → TTS, first words first | `llm.stream`, `tts.first_force_words: 2` | the first two words are spoken while the LLM still generates |
| TTS phrase cache | `tts.cache_size: 256` | common first words ("It is", "The person") are not synthesised again |
| silence trim | `tts.trim_silence` | Kokoro pads each segment with ~0.39 s of silence; it is cut to 20 ms |
| CPU-quota hygiene | `run.cuda_blocking_sync`, `run.gil_switch_interval_ms: 1`, `tts.ort_threads: 1`, vLLM `omp_threads: 1` | no spinning threads, so no stalls under the 4-core quota |
| video-window hold | `vision.video_hold_s: 16` | the window never moves (re-encodes) under a turn; LLM first token max ~115 ms instead of 250–630 |
| choice mode | `llm.choices: letter`, `llm.choice_decoding` | an explicit "A, B, or C?" question gets a one-letter reply; the option's words are spoken (accuracy, §5.4) |
| question hint | `turn.question_hint` | the early transcript ends with "?": speculate at once and end the turn at the trigger even if Smart Turn is unsure (§5.6) |

### 5.3 Ablation ladder (36 clips, clean turns, ms)

| configuration | first byte p50 / p90 | first audible p50 / p90 |
|---|---|---|
| baseline (`default.yaml`: 500 ms silence, full answer before TTS, one GPU) | 1436 / 1897 | not measured (≈ +0.39 s) |
| Phase 1 (Smart Turn) | 1256 / 1562 | not measured |
| + streaming LLM→TTS, prewarm, GIL fix, speech GPU (Dec 11) | 847 / 1488 | not measured |
| 4 keyframes + all latency flags (Q5b) | 316 / 508 | not measured (≈ +0.39 s) |
| video input + speculation (Q14) | 409 / 664 | 811 / 1069 |
| + silence trim (Q16) | 409 / 565 | 429 / 585 |
| + Kokoro conv search `DEFAULT`, 6 speculations, prewarm every frame (Q20) | 372 / 460 | 392 / 480 |
| + ASR prefix reuse (Q27) | 370 / 419 | 390 / 439 |
| + memory, video first (Q29; the same prompt for a first question) | 369 / 455 | 389 / 475 |
| + window hold, choice mode, greedy (Q31) | 370 / 449 | 390 / 469 |
| + the letter by a token mask (Q32) | 370 / 417 | 390 / 437 |
| **+ question hint (Q33 = `phase3.yaml`; round 19)** | **369 / 414** | **389 / 434** |

One run per row (Q29 and Q31 from round 17, Q32 from round 18). Between runs of one config the
p90 moves by up to ~60 ms (next table), so p90 steps under that size are not significant.

**Reproducibility across runs.** Quiet CPU slice (≤ 0.4% throttled periods), 36 single-question
clips each; rounds run two hosts in parallel, so rows of one round share the slice.

| config | run | clean first audible p50 / p90 / max | all turns p50 / p90 | audible < 500 ms |
|---|---|---|---|---|
| Q20 | round 6 | 391 / 544 | 410 / 784 | – |
| Q20 | round 7 | 392 / 480 | 399 / 639 | 29 / 36 |
| Q20 | round 9 | 390 / 478 | 410 / 970 | 28 / 36 |
| Q20 | round 10 | 390 / 511 | 409 / 532 | 26 / 36 |
| Q20 | round 12 | 389 / 475 | 389 / 612 | 31 / 36 |
| **Q27** | round 11 | 389 / 497 | 389 / 551 | 29 / 36 |
| **Q27** | round 12 | **390 / 439** | **390 / 498** | **32 / 36** |
| Q29 (Q27 + memory) | round 15 | 390 / 489 / 575 | 400 / 684 | 31 / 36 |
| Q29 | round 17 | 389 / 475 / 527 | 392 / 610 | 30 / 36 |
| Q31 (+ window hold, choice mode, greedy) | round 15 | 389 / 444 / 492 | 406 / 600 | 32 / 36 |
| Q31 | round 17 | 390 / 469 / 480 | 398 / 479 | 33 / 36 |
| Q31 | round 18 | 390 / 451 / 490 | 400 / 549 | 32 / 36 |
| Q32 (Q31 + letter by token mask) | round 18 | 390 / 437 / 3583¹ | 390 / 679 | 32 / 36 |
| Q32 | round 19 | 389 / 430 / 474 | 390 / 496 | 32 / 36 |
| **Q33 (Q32 + question hint) = `phase3.yaml`** | round 19 | **389 / 434 / 480** | **390 / 587**² | **32 / 36** |

¹ One turn outside the poll windows hit a 2.2 s stall of the speech GPU (Kokoro took 2.2 s for
"A tea." on 0.12 s of CPU; Whisper had stalled just before): a shared-node event, not the agent.
The other 30 clean turns are under 500 ms (max 475 ms).
² 8 of Q33's 36 turns overlapped a poll window, 5 of Q32's (random exposure); clean turns are the
same. The question hint ended 3 turns: on TTS-spoken questions Smart Turn is mostly sure.

**Where the time goes** (Q32, round 18; Q33 has the same path, server trace, p50 over 56 answered turns;
runs/20261214_200501_ws_Q32_r18).

| stage | p50 (ms) |
|---|---|
| speculative end of turn (96 ms silence + Smart Turn + VAD frame timing) | 111 |
| ASR (Whisper, mostly reused from the pause) | 21 |
| LLM request → first token (the video already in the prefix cache) | 67 |
| first token → first audio chunk | 45 |
| real end-of-turn decision (releases the held audio) | 329 |
| **server TTFAB** ≈ max(decision, answer ready) + send | **353** |

At the client the first byte arrives at p50 370 ms (network and client, ~17 ms) and the first
audible sample at 390 ms (the silence trim keeps a 20 ms lead-in).

Since Q20, about half of the answers are ready before the decision. For those,
$T_\text{FAB} \approx$ the 300 ms decision plus ~30 ms of processing and playback. That is the
~390 ms floor.

**Remaining tail.**
- About every 16 s the video window moves. The new window takes ~650 ms to encode, and an answer
  that falls just after a move had an LLM first token of 450–600 ms, with or without memory.
- **Fix, the window hold** (`vision.video_hold_s: 16`, Q30): the window start is held from the
  user's speech start until that turn is over and answered; the window grows by up to 16 s
  instead (vLLM then takes up to 25 two-second videos), and the move with its re-encode runs while
  the answer plays. Single questions, rounds 15 and 17: every clean turn under 500 ms (max 492
  and 480 ms vs 575 and 527 for Q29); LLM first token max 116 / 114 ms vs 414 / 251.
- One release bug showed in the sessions (round 16): a cancelled answer to the first part of a
  resumed question marked the hold "answered", so the window moved under the real answer
  (688 ms). The hold now ends only when one turn id is both over and answered; regression test
  in `tests/test_robustness.py`.

**Rejected after measurement.** Each item kept its flag or was removed; details in
`../notes/phase3_results.md`.
- **Speculation at 64 ms** (Q24): it collides with the 64 ms ASR preview; 0 ms gain.
- **Phoneme-keyed phrase cache** (Q25): no measurable gain.
- **Whisper int8_float16:** slower.
- **Whisper decoder-prefix reuse:** CTranslate2 spends as long on forced tokens as on generated ones.
- **Sliding video window:** a full recompute at every chunk.
- **One process per model:** worse under the CPU quota.

**A product trade-off, not adopted.** A 200 ms end-of-turn decision (Q23) gives clean p50 352 ms.
But answers to half a question are then heard in 28 of 36 clips instead of ~15.

### 5.4 Visual-verbal accuracy

401 multiple-choice questions on 113 Perception Test validation videos. Offline harness
(`benchmarks/accuracy_eval.py`), greedy decoding, video-level bootstrap 95% intervals. The
answer is the *spoken* reply, scored against the options.

| setting | accuracy |
|---|---|
| published, Qwen2.5-VL-7B, Perception Test *test* split (whole video, letter answer) | 70.5 |
| our run of that reference protocol (validation subset) | 64.3 [59.7, 69.0] |
| live visual input (1 fps video), letter answer | 62.6 [57.2, 67.9] |
| live agent: spoken question, spoken free answer | 54.1 [49.4, 58.6] |
| full live chain (+ Whisper transcript), free answer | 49.1 [44.4, 53.8] |
| full live chain with ASR prefix reuse (Q27, Q29) | 50.9 [46.1, 55.6] (whole-transcript control 50.6; paired +0.2 [−3.0, +3.5]) |
| full live chain, choice mode, first parser, whole-question transcripts (Dec 12) | 57.6 [52.9, 62.4]; strict scorer 56.1 |
| same, hardened parser (review M6) | 57.1 [52.3, 61.9]; paired vs the first parser −0.5 [−1.9, +0.8] |
| **full live chain as `phase3.yaml` runs it: choice mode, hardened parser, ASR reuse** | **55.6 [50.8, 60.0]; paired +4.7 [+0.0, +9.4] vs free** (59 right / 40 wrong flips) |

- **Biggest loss: the spoken answer format** (−8.8 points). Options read inside a sentence are
  harder for the model than options as a list.
- **Choice mode** (`voice_agent/llm/choices.py`, in `phase3.yaml` since Dec 14):
  - finds an explicit list at the end of the transcript ("is it A, B, or C", "do you think it is
    A or B"); it needs an "or", and "A or B" without commas only for short options (≤ 5 words);
  - sends the question as a lettered list;
  - forces a one-letter reply (`llm.choice_decoding`: vLLM structured output, or a logit mask
    over the letters' token ids with one output token);
  - speaks the chosen option's words.

  Anything else is answered freely: no "or", a doubtful list, or a reply without a valid letter
  (the fallback). Natural phrasings that used to misfire ("Is it raining, John?", "Is it safe, do
  you think?") are now free answers (`tests/test_choices.py`). The review (M6) noted that the
  first parser was built around the benchmark's own sentence template; the hardened parser keeps
  the gain (−0.5 points, n.s.) without the misfires.
- **Live 36-clip runs:** Q27 66.7% and 72.2%; Q29 (free answers) 69.4% twice; Q31 (choice mode)
  66.7% twice. The clips flip both ways between the two modes (choice mode wins all the "water
  temperature" questions and loses some "action not related to tea" ones). One question is 2.8
  points, so the 401-question numbers are the reference.

### 5.5 Conversational context (memory)

`llm.history_turns: 4` keeps the last four exchanges. Prompt layout with `llm.video_first: true`:

$$\big[\ \text{sys},\ \ \text{user}(V,\ q_{n-4}),\ a_{n-4},\ \text{user}(q_{n-3}),\ \dots,\ a_{n-1},\ \text{user}(q_n)\ \big]$$

- **Video first.** The video $V$ comes right after the system prompt, so a new exchange only adds
  text *after* the cached visual prefix.
- **Turns first** (the default layout): history before $[V, q_n]$ changes the text in front of
  ~3.4k cached video tokens at every turn. The next prewarm then encodes the whole window again
  (up to 1.15 s of GPU).
- **No history:** both layouts give the same prompt (`tests/test_prompt_layout.py`).
- **Interrupted exchanges** are not stored.

Test set: 8 sessions, 36 questions (`benchmarks/build_session_clips.py`). Each question is
asked 3 s after the previous one ends. `benchmarks/ws_session_bench.py` streams a session and
scores every question. Clean turns, first audible:

| configuration | follow-ups p50 / p90 | LLM first token, follow-ups p50 / p90 | prewarms > 500 ms |
|---|---|---|---|
| no memory (Q27) | 391 / 516 | 61 / 100 | 20 of 513 |
| memory, turns first (Q28) | 409 / 586 | 62 / 128 | 52 of 514 (up to 1.15 s) |
| **memory, video first (Q29; in `phase3.yaml`)** | 409 / 520; other host 390 / 566 | 63 / 70; other host 61 / 152 | 22 of 515 |

- **Cost.** Paired per question, Q29 − no memory: p50 +0 ms, mean +6 ms. For comparison, two Q29
  runs differ by a mean of 15 ms.
- **Recall probe.** Two questions, then "What was my first question?" and "Which option did you pick for it?":

  | configuration | first question named | its option named |
  |---|---|---|
  | memory, video first | 5 of 6 | 5 of 6 |
  | memory, turns first | 2 of 3 | 0 of 3 |
  | no memory | 0 of 6 | 0 of 6 |

- **Accuracy on the session questions:** 21/36 with memory vs 24/36 without (5 worse, 2 better;
  not significant). With memory, answers get shorter and copy the style of earlier replies.

### 5.6 Live browser test (webcam + microphone)

**Setup.** `scripts/live.sh` starts vLLM, the agent server and the browser client. The browser
ran on a laptop reached through an SSH port forward, with headphones. One speaker asked free
questions about objects held up to the camera, plus some chat.

**What is measured.**
- **Server TTFAB** (the challenge's metric): end of speech → first answer audio sent, from the
  server's trace. `benchmarks/live_summary.py RUN_DIR` groups the turns.
- **Response on the page:** first audible answer sample at the laptop minus the capture time of
  the speech end the VAD reported. Barge-in stop: audible stop minus the capture time of the new
  speech's start. Both are measured in the browser.
- **The gap between them** is network and playback: response = server TTFAB + 94–168 ms
  (p50 127 ms) over this tunnel.

**Results** (server TTFAB, ms; stall = a turn hit by the node's GPU-monitor poll, §8):

| configuration | group | turns | p50 | max | under 500 ms |
|---|---|---|---|---|---|
| `Q32b` (7 sessions) | questions | 40 | 506 | 1838 | 19 of 40 |
| | statements | 17 | 413 | 1864 | 11 of 17 |
| | stalls | 12 | 787 | 2276 | 0 of 12 |
| **`Q33b` (question hint, 1 session)** | **questions** | **16** | **402** | **490** | **16 of 16** |
| | statements | 7 | 927 | 1767 | 3 of 7 |
| | stalls | 2 | 1486 | 2436 | 0 of 2 |

Run directories: `runs/20261214_222951_server_live` and `runs/20261214_230831_server_live`.

**What the live test showed.**
- **Smart Turn was unsure on many complete questions.** It works on audio only. On this
  speaker's questions, for example "What about this?" and "What is your name?", it gave
  P(complete) 0.01–0.43. Those turns waited the 0.5 s middle band or the 1.5 s fallback. These
  were the only regular causes of a question over 500 ms.
- **The question hint fixes it** (`turn.question_hint`, Q33). The early transcript
  (`asr.preview_silence_ms`) is ready about 100 ms into the pause. If it ends with "?" (at least
  2 words), the agent:
  - speculates at once, whatever P(complete) is;
  - ends the turn at the 300 ms trigger.

  In the live session it ended 3 turns that Smart Turn scored 0.08–0.22, at 358–461 ms.
- **Statements still wait** when Smart Turn is unsure. "No." or "I'm taking my tongue out." took
  0.9–1.8 s. A "." is a much weaker signal than "?", because Whisper also ends fragments with a
  full stop.
- **Free answers start later than choice answers.** The first two words must be generated, so
  LLM first token + first TTS chunk is ~250 ms instead of ~110 ms. Speculation hides this in the
  300 ms wait when it runs.
- **Barge-in on the page:** 193–199 ms in 4 interruptions, including the tunnel and the audio
  output buffer. The server sends the stop < 5 ms after detection. A client on the node measures
  p50 103 ms (§6).
- **Answers about held objects** were right for a water bottle (brand read from the label), a
  toothpaste tube, a pen, a keychain with a carabiner and a red bracelet. Counting fingers and
  pens was unreliable.

**Cut-off risk of the question hint, offline.** `benchmarks/vad_eval.py --asr` runs Whisper on
every early-transcription request; the text is handed back 40 ms later. Data: 144 labelled
turns, 39 of them questions, 67 with an inserted 0.5–1.2 s thinking pause. Speculation is not
modelled; it never changes when a turn ends. Run: `runs/20261214_230623_question_hint`.

| `phase3` end of turn | questions: delay p50 / p90 | questions waiting for the fallback | cut-offs, all turns | cut-offs, questions |
|---|---|---|---|---|
| without the hint | 361 / 1356 ms | 30.8% | 44.4% | 38.5% |
| **with the hint** | **340 / 383 ms** | **2.6%** | 45.8% | 43.6% |

The cost is 2 more cut-offs in 144 turns. Both are pauses inside a question whose first part
already reads as one. A cut-off answer is dropped on the merge path when the user goes on (§3.2).

**Benchmark and adoption.** On the 36 TTS-spoken clips, Q33 and Q32 ran in parallel on one quiet
slice (round 19, 0.2% throttled periods). Results:
- clean first audible: 389 / 434 / 480 vs 389 / 430 / 474 ms;
- under 500 ms: 32 of 36 for both;
- correct answers: 25 vs 24 of 36;
- 0 premature cut-offs.

The hint therefore costs nothing on the benchmark and fixes the live questions. It is in
`phase3.yaml` (and `phase4.yaml`) since Dec 14 night. Runs: `runs/20261214_232209_ws_Q33_r19`
and `runs/20261214_232220_ws_Q32_r19`.

---

## 6. Phase 4: barge-in

**Measure.**
$$t_\text{barge} = \underbrace{t_\text{detect}}_{\text{user speech start}\,\to\,\text{server decides}} + \underbrace{t_\text{cancel}}_{\text{decision}\,\to\,\text{client flushes playback}}$$

**Cancel path** (`interrupt.barge_in`, `interrupt.barge_in_min_speech_ms: 64`):
1. While an answer plays, the VAD confirms user speech after 64 ms instead of the usual 250 ms.
2. One `Interrupt` event cancels the turn in every stage:
   - the LLM stream is closed, and vLLM aborts the request;
   - TTS stops synthesising;
   - the outbox drops queued audio and sends `interrupt`;
   - the client drops its playback buffer at once.
3. The cancelled exchange is kept out of the history.

**Benchmark.** `ws_bench.py --barge-in-after-s T` plays a short interruption ("wait, stop …")
$T$ seconds after the first answer byte, in each of the 36 clips.

| run | interruption at | measured | detect p50 / max | cancel p50 / max | **total p50 / p90 / max** | audio chunks after the interrupt |
|---|---|---|---|---|---|---|
| Q31b (= `phase4.yaml` but the choice grammar; same barge-in path) | 0.5 s | 35 (1 answer had ended) | 92 / 120 | 11 / 23 | **103 / 123 / 125 ms** | 0 |
| Q31b | 0.3 s | 36 | 80 / 148 | 11 / 18 | **84 / 123 / 163 ms**¹ | 0 |
| Q20b (`phase4.yaml` of Dec 13) | 0.5 s | 34 (2 answers had ended) | 92 / 132 | 11 / 20 | 103 / 124 / 143 ms | 0 |
| real barge-in path only (Q16b) | 2.0 s | 11 (25 answers had ended) | – | – | 102 / 123 / 123 ms | 0 |
| Dec 12 `phase4.yaml` | 0.5 s | 36 | 92 / – | 11 / – | 103 / 124 / 143 ms | 0 |

¹ One of 36 (a continuation whose speech took 148 ms to confirm instead of the usual 80–92 ms);
the other 35 were stopped within 124 ms.

- **70 of the 71 interruptions of the two Q31b runs were stopped within 150 ms** (and all 34 of
  Q20b's), with no answer audio arriving after the interrupt and no false barge-ins.
- **Detection dominates:** 64 ms of confirmed speech plus 32 ms VAD frames.
- **Cancel** takes ~11–20 ms: bus → stages → WebSocket → client flush.
- **Which path is measured:** at 0.5 s most interruptions fall inside the 1.5 s merge window and
  take the continuation path (same cancel code); 2.0 s tests the pure barge-in path.

---

## 7. Reproducibility and code quality

| item | where |
|---|---|
| environment (Python 3.11, torch 2.11 cu129, vLLM 0.25.1 wheel for glibc 2.28); fails if a GPL package (`phonemizer`, `espeakng-loader`, `av`) is installed | `scripts/setup_env.sh` |
| caches and model weights inside the project folder | `../env.sh` |
| VLM server with the config's GPU, context length and video limits | `scripts/serve_vlm.py --config configs/phase3.yaml` |
| agent server | `python -m voice_agent.server --config configs/phase4.yaml` |
| browser client (mic, webcam, playback) | `web/` (`python -m http.server 8080 --directory web`) |
| one benchmark run: start the server, replay 36 clips over the WebSocket, stop | `scripts/run_ws_bench.sh CONFIG NAME [--jitter-ms 40] [--drop-at-s 5 --outage-s 1] [--barge-in-after-s 0.5]` |
| multi-question sessions | `BENCH=benchmarks/ws_session_bench.py scripts/run_ws_bench.sh …` |
| readable run report (TTFAB p50/p90/p95, clean / overlapping split, per stage, accuracy, transport counters) | `python benchmarks/report.py runs/<run>` |
| VAD, frame-filter and accuracy harnesses | `benchmarks/vad_eval.py`, `frame_eval.py`, `accuracy_eval.py` |
| every measured step as a config | `configs/ablation/` (`extends:` chain), checked by `tests/test_config_tracer.py` |
| each run directory keeps its resolved `config.yaml`, `server.log`, `trace.jsonl`, `results.jsonl` | `runs/` |
| container | `docker/Dockerfile` + `docker/entrypoint.sh`: runs the same `scripts/setup_env.sh`, then vLLM, the agent server and the browser client (not built on the development cluster, which has no Docker) |
| environment template, data build | `env.example.sh`; README "Data" (every set is built from public CC BY 4.0 data by a script) |
| result files of every cited run (`runs/` itself is not tracked) | `results/` (`scripts/export_results.py`: the `report.py` output and the resolved config of each run) |
| offline evaluation runs (exported to `results/` like the benchmark runs) | VAD / end of turn: runs/20261211_183839_final_turn_eval_conv (conversational), runs/20261211_183912_final_vad_eval (read speech); frame filter: runs/20261211_190101_frame_eval; accuracy (401 questions): runs/20261212_011553_acc_ref_valid401, runs/20261212_014041_acc_D2_streamvideo_untilend, runs/20261212_015737_acc_D6_live_K4_w8, runs/20261212_063142_acc_VJ16s16c2_letter, runs/20261212_071915_acc_VJ16s16c2f1_letter, runs/20261212_071315_acc_VJ16s16c2f1_voice, runs/20261212_073413_acc_VJ16s16c2f1_asr, runs/20261214_122655_acc_VJ16_asr_reuse150, runs/20261214_185059_acc_C3r_choice_asr_hard_reuse |
| demo video (59 s, submitted separately as `demo.mp4`) | recorded with `ws_session_bench.py --record` through the real agent server with the final `phase4.yaml`, rendered by `benchmarks/render_demo.py`: (1) conversation memory, answers heard after 429 / 378 / 349 ms, "What was my first question?" → "Your first question was about what the person is preparing."; (2) barge-in, the answer cut 107 ms after the user starts talking (96 ms to confirm speech, 11 ms cancel + network), the new question answered in 423 ms. A replay of synthesised questions over Perception Test video, not a live webcam (the video says so) |

**Quality.**
- **Tests:** 138 unit and integration tests (`pytest`, no GPU needed, ~5 s), covering transport,
  VAD/endpoint, speculation, frame filter, video window and hold, cancellation, prompt layout,
  choice mode, ASR reuse, TTS trim, failure handling and the config chain.
- **Lint, format, types:** `ruff check`, `ruff format --check` and `mypy voice_agent` (strict
  `disallow_untyped_defs`, pydantic plugin) are clean.
- **Style:** type hints and docstrings throughout.
- **Third-party code:** none copied. Every library and model is listed in `THIRD_PARTY.md` with
  its license.

| component | role | license |
|---|---|---|
| vLLM 0.25.1, Qwen2.5-VL-7B-Instruct | VLM serving, VLM | Apache-2.0 |
| Silero VAD 6.3 | VAD | MIT |
| Smart Turn v3.2 (ONNX, driven by our code) | end-of-turn model | BSD-2-Clause |
| CTranslate2 4.9, faster-whisper-small.en weights | ASR | MIT |
| Kokoro-82M v1.0 ONNX, ONNX Runtime GPU 1.23.2, misaki 0.9.4 (espeak fallback disabled) | TTS | Apache-2.0, MIT, Apache-2.0 |
| PyTorch, NumPy, websockets, aiohttp, pydantic, PyYAML, OpenCV | runtime | BSD / MIT / Apache-2.0 |
| num2words (used by misaki); FFmpeg inside the OpenCV wheel | numbers to words; video decode | LGPL-2.1, unmodified libraries |
| Perception Test, LibriTTS, Smart Turn v3.1 test data | evaluation data (not redistributed) | CC BY 4.0 |

---

## 8. Limitations

- **Shared node.**
  - The GPU-monitor poll (every 15 s, ~2.5 s CUDA stall) affects ~20–25% of turns. Headline numbers
    are clean turns; all-turn numbers are given next to them, and on a dedicated machine every turn
    behaves like a clean one.
  - The account's CPU quota (4 cores for all processes) throttles everything when exceeded. Timed
    runs were started only on a quiet slice, and each run records its throttled periods. Runs that
    overlapped other load are marked invalid in the notes.
- **Replayed users.**
  - Latency and accuracy use Perception Test videos with questions spoken by a TTS voice, streamed
    in real time. Questions follow one template ("… Is it A, B, or C?"), which also shapes the
    choice-mode parser.
  - The live browser test (§5.6) is one speaker, one laptop and one network path. Echo
    cancellation with loudspeakers is unverified, so use headphones.
  - Smart Turn judges audio only. With `turn.question_hint` a spoken question no longer waits for
    it, but a short statement ("No.") still can: 0.9–1.8 s when Smart Turn is unsure.
- **Early answers to half a question.**
  - After "Where is the person?" the agent sometimes starts answering before the options are
    spoken. The continuation cuts the answer (merge path): ~230 ms heard p50, 67 ms with
    `phase4.yaml`'s confirmation, in ~15–19 of 36 clips.
  - A faster decision (200 ms) makes this more frequent.
- **Accuracy evidence.**
  - Live 36-clip accuracy moved ±8 points between runs while the agent sampled at temperature
    0.2; `phase3.yaml` is greedy since Dec 14 (as the offline runs); what still differs between runs
    comes from small differences in Whisper's transcript and in where the turn ends.
  - The 401-question offline numbers are the reference. They use the Perception Test validation
    subset (CC BY 4.0), not the test split behind the published 70.5.
- **Robustness items from the review, fixed** (tests in `tests/test_robustness.py`): a failed VLM
  request is answered with a short spoken apology and the session goes on; a failed TTS segment is
  skipped; an empty or broken video frame is counted as malformed instead of stopping vision; the
  fast barge-in threshold is reset when a turn ends downstream; a 30 s forced cut is never merged
  back and Whisper keeps the *last* 30 s; an answer the user barged in on is not kept in memory;
  a turn rejected by ASR before its confirmation no longer stays "being answered" (it kept the
  fast barge-in threshold on); a TTS segment with no audio is not sent as the first answer audio;
  sessions that may overlap (`transport.max_sessions > 1`) get their own VAD state.
- **Not verified:** the browser client with loudspeakers (echo cancellation); use headphones.
  Tested live in a browser with headphones (§5.6).
