# Benchmark details and experiment log

The [README](../README.md) gives the headline result of each phase; the design and the analysis
are in [REPORT.md](REPORT.md). This page keeps every measured run. A run name such as
`runs/20261214_232209_ws_Q33_r19` refers to its exported report in [`results/`](../results/)
(`<run>.md`, `<run>.results.json`, `<run>.config.yaml`); the raw run folders are not tracked.
`Qnn` is the ablation step `configs/ablation/Qnn_*.yaml`.

**Setup.** One RTX A6000 for vLLM (Qwen2.5-VL-7B-Instruct, bf16), one for the speech models.
Latency: 36 Perception Test clips (a webcam-like video with one spoken multiple-choice question
each) streamed in real time over the WebSocket by a client in its own process
(`benchmarks/ws_bench.py`). TTFAB = true end of the user's speech → first answer audio at the
client. *Clean* turns: see the measurement note in the README; all-turn numbers are given
alongside.
*First audible* = the first answer sample above −40 dBFS as it plays at the client (chunks played
back to back). Until 2026-12-13 every Kokoro segment began with ~0.39 s of silence, so the first
byte came ~0.4 s before anything could be heard; `tts.trim_silence` (Q16, in `phase3.yaml`)
cuts it.

## Latency (TTFAB, clean turns, ms)

| configuration | first byte p50 | p90 | first audible p50 | p90 | run dir |
|---|---|---|---|---|---|
| baseline (`default.yaml`: 500 ms silence, full answer before TTS, one GPU) | 1436 | 1897 | not measured (≈ +0.39 s) | | runs/20261212_085641_ws_baseline_quiet |
| Phase 1 (Smart Turn end of turn; Dec 11) | 1256 | 1562 | not measured (≈ +0.39 s) | | runs/20261211_190145_ws_phase1 |
| Phase 3, Dec 11 (streaming LLM→TTS, prewarm; before the CPU-quota fixes) | 847 | 1488 | not measured (≈ +0.39 s) | | runs/20261211_200108_ws_b_phase3 |
| 4 keyframes + all latency flags (Q5b) | 316 | 508 | not measured (≈ +0.39 s) | | runs/20261212_043606_ws_Q5b_omp1 |
| video input + speculation (Q14, Dec 12; no silence trim) | 409 | 664 | 811 | 1069 | runs/20261212_071338_ws_Q14_fps1 |
| same, second run | 410 | 561 | 806 | 953 | runs/20261212_073436_ws_phase3_final |
| same, control run of Dec 13 | 406 | 561 | 806 | 962 | runs/20261213_155200_ws_Q14_ctrl_trimab |
| Q14 + silence trim (Q16) | 409 | 565 | 429 | 585 | runs/20261213_161219_ws_Q16_trim |
| same, control run of Dec 13 evening | 400 | 547 | 420 | 567 | runs/20261213_201845_ws_Q16_ctrl_r7 |
| Q16 + Kokoro conv search DEFAULT + 6 speculations + prewarm every frame (Q20) | 371 | 524 | 391 | 544 | runs/20261213_195206_ws_Q20_prewarm_frames_r6 |
| Q20, same session as the control above | 372 | 460 | 392 | 480 | runs/20261213_201903_ws_Q20_prewarm_frames_r7 |
| same (Q20), third run | 370 | 458 | 390 | 478 | runs/20261213_211043_ws_Q20_ctrl_r9 |
| Q20 control of Dec 14 (hosts swapped vs the next row) | 369 | 455 | 389 | 475 | runs/20261214_120414_ws_Q20_ctrl_r12 |
| Q20 + ASR reuse (Q27) | 370 | 419 | 390 | 439 | runs/20261214_120403_ws_Q27_asr_reuse_r12 |
| same (Q27), first run | 369 | 477 | 389 | 497 | runs/20261214_113255_ws_Q27_asr_reuse |
| Q27 + memory, video first (Q29), round 15 | 370 | 469 | 390 | 489 | runs/20261214_190926_ws_Q29_ctrl_r15 |
| same (Q29), round 17 | 369 | 455 | 389 | 475 | runs/20261214_193905_ws_Q29_ctrl_r17 |
| Q29 + window hold + choice mode + greedy (Q31), round 15 | 369 | 424 | 389 | 444 | runs/20261214_190910_ws_Q31_r15 |
| same (Q31), round 17 | 370 | 449 | 390 | 469 | runs/20261214_193919_ws_Q31_r17 |
| Q31 with the letter by a token mask (Q32), round 18 | 370 | 417 | 390 | 437 | runs/20261214_200501_ws_Q32_r18 |
| Q31 (choice grammar), round 18, same slice | 370 | 431 | 390 | 451 | runs/20261214_200511_ws_Q31_r18 |
| **Phase 3 recommended: Q32 + question hint (Q33 = `phase3.yaml`), round 19** | **369** | **414** | **389** | **434** | runs/20261214_232209_ws_Q33_r19 |
| Q32, round 19, same slice | 369 | 410 | 389 | 430 | runs/20261214_232220_ws_Q32_r19 |

First audible for the Dec 12 runs was computed afterwards (review of 2026-12-13); the Dec 13
runs measure it in `ws_bench`. All 36 turns, first audible p50 / p90:
Q20 399 / 639 and 410 / 784 ms, Q16 control 461 / 1142 ms; first audible under 500 ms in 29 of 36
clips (Q20, same session) vs 22 of 36 (Q16). The Q20 steps (`configs/ablation/Q17..Q20`):

- `tts.cudnn_conv_algo_search: DEFAULT`: every phrase gives Kokoro new convolution shapes and the
  default EXHAUSTIVE search re-plans them each time (2-word segment 151 → 115 ms offline).
- `turn.speculative_max: 6` (was 3): the pauses inside a question used up all 3 speculations, so
  14 of 36 final questions waited for the real end-of-turn decision (Q18: 2 of 36).
- `llm.prewarm_every_frame: true`: the vLLM prefix pre-fill runs at every new video frame, so the
  answer no longer waits for a pre-fill at the user's pause (p50 ~40 ms → 0 ms).
- `asr.reuse_min_pause_ms: 150` (Q27, Dec 14): a question continued after a long pause is
  transcribed only from that pause on, with the earlier text as Whisper's context
  (`voice_agent/asr/reuse.py`). Whisper on the answers that waited for it ~85 → ~20 ms; all-turn
  first audible p90 498 vs 612 ms (same round); offline accuracy (401 questions) 50.9 vs 50.6%.
- `llm.history_turns: 4` + `llm.video_first: true` (Q29, Dec 14): conversation memory, which the
  challenge requires. The video goes in the first user message and the remembered turns after
  it, so a new turn changes only text after the cached video (see below).
- `vision.video_hold_s: 16` (Q30, Dec 14 evening): the video window does not move (re-encode,
  ~650 ms) between the user's speech start and their answer; LLM first token max ~115 ms instead
  of 250–414 ms in the same rounds.
- `llm.choices: letter` + `llm.temperature: 0` (Q31): choice mode (accuracy section below) with
  greedy decoding.
- `llm.choice_decoding: tokens` (Q32): the letter is forced by a logit mask over the
  letters' token ids (vLLM `allowed_token_ids`, one output token) instead of a structured-output
  grammar: same letters, LLM first token p50 67 vs 84 ms (round 18).
- `turn.question_hint: true` (Q33 = `phase3.yaml`, Dec 14 night, from the live browser test):
  when the early transcript of the pause ends with "?", the agent speculates at once and ends the
  turn at the 300 ms trigger even if Smart Turn (audio only) is unsure. Live it had scored clear
  questions 0.01–0.43, so they waited 0.5–1.5 s: server TTFAB of questions under 500 ms 19 of 40
  before, 16 of 16 after (p50 402, max 490 ms). On the 36 TTS-spoken clips Smart Turn is mostly
  sure: the same latency and 32/36 under 500 ms (round 19), 25 vs 24 of 36 right. Offline cut-off
  check (`benchmarks/vad_eval.py --asr`, 144 labelled turns): questions' delay p90 1356 → 383 ms,
  2 more cut-offs (report §5.6).

## Conversation memory (multi-question sessions)

`benchmarks/build_session_clips.py` joins the questions about one video into one session (8
videos, 36 questions, the next question 3 s after the previous one ends);
`benchmarks/ws_session_bench.py` streams it and scores every question. Rounds 13 and 14 (quiet
CPU slice, two hosts in parallel), first audible answer, clean turns:

| configuration | follow-up questions p50 / p90 | LLM first token, follow-ups p50 / p90 | prewarms > 500 ms | run dir |
|---|---|---|---|---|
| no memory (Q27) | 391 / 516 | 61 / 100 | 20 of 513 | runs/20261214_131318_ws_Q27_nomem_sessions |
| memory, turns before the video (Q28) | 409 / 586 | 62 / 128 | 52 of 514 (up to 1.15 s) | runs/20261214_125812_ws_Q28_history |
| **memory, video first (Q29; in `phase3.yaml`)** | 409 / 520 | 63 / 70 | 22 of 515 | runs/20261214_125827_ws_Q29_videofirst |
| same (Q29), other host | 390 / 566 | 61 / 152 | 22 of 514 | runs/20261214_131306_ws_Q29_videofirst_r14 |

Paired per question (both turns clean), Q29 vs no memory: p50 +0, mean +6 ms; the two Q29 runs
differ from each other by a mean of 15 ms. A memory probe (`../data/clips/pt_memory_probe`: two
questions, then "What was my first question?" and "Which option did you pick for it?"; 3 videos,
2 runs) gets the first question right 5 of 6 times and its option 5 of 6 (no memory: 0 of 6). On
the sessions' multiple-choice questions memory scores 21/36 in both runs vs 24/36 without (5 worse,
2 better; not significant). The slowest answers (LLM first token 450–600 ms, with and without
memory) came right after the video window moved (every 16 s; the new window takes ~650 ms to encode).
The window hold (`vision.video_hold_s`, now in `phase3.yaml`) keeps the window still from the
user's speech start until the answer is out:

| configuration (round 16, same slice) | clean first audible p50 / p90 | LLM first token p50 / p90 | accuracy | run dir |
|---|---|---|---|---|
| Q29 (memory, video first) | 409 / 567 | 60 / 91 | 23/36 | runs/20261214_192939_ws_Q29_sess_r16 |
| Q31 (+ window hold, choice mode, greedy) | 391 / 550 | 91 / 157 | 24/36 | runs/20261214_192950_ws_Q31_sess_r16 |

One Q31 answer still waited for a moved window (688 ms): a turn the user resumed after a pause
released the hold early. That is fixed (the hold now ends only when the same turn id is both
over and answered; `tests/test_robustness.py`).

Faster, at a cost (not in `phase3.yaml`): the end-of-turn decision at 200 ms of silence instead of
300 (`turn.trigger_silence_ms: 200`, Q23) gives clean first audible 352 / 520 ms, but answers to
half a question are heard in 28 of 36 clips instead of ~15 (≈ 215 ms each, 85 ms with barge-in on;
runs/20261213_204506_ws_Q23_frames_trigger200).

**Trade-off of the trim.** The benchmark questions pause 250 ms before their options ("Where is
the person? … Is it A, B, or C?"), and the agent sometimes answers the first half; the answer is
cut as soon as the user goes on (`interrupt.merge_window_s`). The 0.39 s of leading silence used
to hide those early answers. With the trim they are heard: 17 early answers in 13 of 36 clips
(Q14: 1), 45–389 ms each before the cut (p50 ≈ 210 ms). With `phase4.yaml`'s 64 ms barge-in
confirmation the cut comes sooner: ≈ 50 ms p50, at most ~150 ms (runs/20261213_165312_ws_Q16b_bargein20).
Q20 (6 speculations) answers early about as often: 16 and 19 early answers heard in its two runs
(p50 ≈ 230 ms; with `phase4.yaml`'s confirmation p50 67 ms, runs/20261213_195219_ws_Q20b_bargein05).

Per stage (Q16, p50): speculative end of turn 142, ASR 34, LLM first token 83,
first audio chunk 46, real end-of-turn decision 330 → server TTFAB 431 ms. With Q20, 20 of 36
answers were ready before the decision at 300 ms of silence (14 speculated late, 2 not at all):
that decision plus playback is now the floor of TTFAB, at ~390 ms.

## Barge-in (`phase4.yaml`)

User speech during an answer → agent audio stopped at the client (64 ms confirmation), 0 audio
chunks after the interrupt in every run:

| run | interruption starts | measured | merge path / barge-in path | p50 | p90 | max (ms) |
|---|---|---|---|---|---|---|
| Dec 12, no trim (runs/20261212_075511_ws_phase4_bargein) | 0.5 s after the first answer byte | 36 | 29 / 7 | 103 | 124 | 143 |
| Dec 13, with trim (runs/20261213_163231_ws_Q16b_bargein05) | 0.5 s | 34 (2 answers had ended) | 28 / 6 | 104 | 139 | 176 |
| Dec 13, with trim (runs/20261213_165312_ws_Q16b_bargein20) | 2.0 s | 11 (25 answers had ended) | 0 / 11 | 102 | 123 | 123 |
| Dec 13, `phase4.yaml` of then = Q20 + barge-in (runs/20261213_195219_ws_Q20b_bargein05) | 0.5 s | 34 (2 answers had ended) | not split | 103 | 124 | 143 |
| **Dec 14, Q31b = today's `phase4.yaml` with the choice grammar (runs/20261214_202851_ws_Q31b_bargein05)** | 0.5 s | 35 (1 answer had ended) | not split | **103** | **123** | **125** |
| **same, earlier interruption (runs/20261214_202840_ws_Q31b_bargein03)** | 0.3 s | 36 | not split | **84** | **123** | **163**¹ |

¹ One of 36: a continuation (merge path) whose speech took 148 ms to confirm (usually 80–92 ms);
the other 35 were stopped within 124 ms. `phase4.yaml` (Q32b) differs from Q31b only in how the
letter of a choice answer is decoded, which is not on the barge-in path. Answers in choice mode
are short, so some end before the interruption: at 0.5 s one had ended, at 0.3 s none.

At 0.5 s the interruption falls inside the 1.5 s merge window, so most are handled as a
continuation of the question. 2.0 s tests the real barge-in path. Two interruptions in the 0.5 s
trim run took 165 and 176 ms (cancel step 53 and 64 ms instead of ~11; cause not found; seen in one
run only).

## Transport robustness (Phase 1)

With `phase4.yaml`, 36 clips each: **jitter** (each audio frame delayed by a random 0–40 ms, order kept): all answered, 0 lost or duplicated frames,
clean TTFAB 456 / 665 ms (runs/20261212_081551_ws_phase4_jitter). **Connection killed for 1 s**
(30 clips): every session resumed, 0 audio frames lost or duplicated, answers produced during the
outage delivered after the resume (runs/20261212_083612_ws_phase4_drop).

## VAD and end of turn (Phase 1, conversational test set)

| | turn-end delay p50 / p90 | cut-offs | false turns/min |
|---|---|---|---|
| baseline (500 ms silence) | 563 / 682 ms | 52.8% | 1.06 |
| Phase 1 (Smart Turn v3.2 + level gate + no-speech filter) | 285 / 542 ms | 22.9% | 0.15 |

Window-level VAD precision / recall 0.981 / 0.954 (`benchmarks/vad_eval.py`).

## Frames and tokens (Phase 2)

The frame-difference gate drops 57% of frames (96% of dropped frames stay within 25 dB PSNR of a
kept one); 4 keyframes over 8 s ≈ 560 prompt tokens. The final configuration instead sends the
last 16-32 s as 1 fps video (≈ 3.4k tokens), pre-filled in vLLM's prefix cache while the user speaks.
While the user speaks and is answered, the window start is held (`vision.video_hold_s: 16`): the
window grows by up to 16 s instead of moving, so no answer waits for the ~650 ms re-encode of a
moved window (prompt p50 4.8k, max 6.3k tokens in multi-question sessions).

## Visual-verbal accuracy (401 Perception Test validation questions, offline, greedy)

| setting | accuracy [95% CI] |
|---|---|
| published, Qwen2.5-VL-7B, Perception Test **test** split (offline evaluation) | 70.5 |
| our reference run of that protocol (original videos, letter answers) | 64.3 [59.7, 69.0] |
| live input, letter answers: 4 keyframes / 1 fps video | 58.9 / 62.6 |
| live agent setting (spoken question, spoken free answer): 4 keyframes / video | 50.1 / 54.1 [49.4, 58.6] |
| the full live chain (+ Whisper's transcript of the question), free answer, ASR reuse (Q27/Q29) | 50.9 [46.1, 55.6] |
| **the full live chain, choice mode (`llm.choices: letter`; `phase3.yaml` since Dec 14)** | **55.6 [50.8, 60.0]**; paired vs free +4.7 [+0.0, +9.4] |

CIs are video-level bootstrap intervals (`benchmarks/accuracy_eval.py`). The 70.5 and the
sub-500 ms latency come from different settings: 70.5 is an offline evaluation with the whole
video and a letter answer; the live agent sees only the stream up to the end of the question
and answers in speech, which costs ~9 points by itself ([REPORT.md](REPORT.md) §5.4).

**Choice mode** (`voice_agent/llm/choices.py`) wins about half of that back. When the transcript ends in
an explicit list ("… is it A, B, or C?", "do you think it is A or B?"), the question goes to the
VLM as a lettered list, the reply is forced to one letter (`llm.choice_decoding`), and the chosen
option's own words are spoken. Anything else (no "or", a doubtful list, an invalid letter) is
answered freely, so open questions behave exactly as before. Parsed as a choice: 362 of 401
Whisper transcripts. On the 36 live sample clips the two modes are level (24 vs 25 of 36 in two
rounds each; the clips flip both ways), which a 36-clip set cannot separate.
