# Benchmark report: 20261212_085641_ws_baseline_quiet

Clips 36 (1 run(s)); answered 36, no answer 0, errors 0.

## Time to first audio byte (end of user speech -> first answer audio)

| | mean | p50 | p90 | p95 | max | share < 500 ms |
|---|---|---|---|---|---|---|
| TTFAB (ms) | 1753 | 1526 | 2990 | 3342 | 4060 | 0% |

## Stage breakdown (ms; share = stage mean / TTFAB mean)

| stage | mean | p50 | p90 | p95 | max | share |
|---|---|---|---|---|---|---|
| endpointing (speech end -> VAD decision) | 523 | 521 | 542 | 542 | 583 | 30% |
| ASR final pass | 354 | 156 | 1022 | 1789 | 2108 | 20% |
| transcript -> LLM request | 2 | 2 | 3 | 3 | 3 | 0% |
| LLM: request -> first token | 539 | 479 | 933 | 1063 | 1516 | 31% |
| TTS: first token -> first audio chunk | 307 | 263 | 506 | 578 | 783 | 18% |
| audio chunk -> sent | 12 | 10 | 22 | 25 | 35 | 1% |

## Accuracy

Overall multiple-choice accuracy: **61.1%** (n=36 clips, 36 answered; a clip with no answer counts as wrong).

| area | accuracy | n |
|---|---|---|
| abstraction | 0% | 1 |
| memory | 100% | 1 |
| physics | 36% | 14 |
| semantics | 80% | 20 |

## ASR and VAD

* WER vs the spoken question: **3.3%**; exact transcripts 72%.
* VAD start error (detected - true, ms): mean -7, p50 -10, p95 14, max 124.
* VAD end error (detected - true, ms): mean 42, p50 50, p95 82, max 107.
* False turns (extra turns besides the question): 5 in 5 clip(s); premature cut-offs of the question: 0.
* Spurious answers (non-question turns answered out loud): 5; turns dropped on purpose: 0; questions wrongly dropped: 0.
* Answer length: mean 23 tokens (p95 47); prompt mean 323 tokens.

## Transport (summed over clips)

| reconnects | resent_frames | lost_frames | session_resets | dup_audio_out | server connections | server gap_frames | server dup_audio | server malformed | server video_dropped | server out_dropped |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 36 | 0 | 0 | 0 | 24 | 0 |

## Outside interference (shared machine)

Turns whose critical window (speech end -> first audio) overlapped a periodic outside event: every 15 s at +0.3 s, lasting 2.9 s (here: the node's GPU-monitoring `nvidia-smi` poll; GPU persistence mode is off).

| turns | n | mean | p50 | p90 | p95 | max |
|---|---|---|---|---|---|---|
| clean | 22 | 1554 | 1436 | 1897 | 2589 | 2960 |
| overlapping a poll | 14 | 2065 | 1685 | 3647 | 3924 | 4060 |

## Wrong answers

| clip | question | expected | answer |
|---|---|---|---|
| video_10993_q2 | What action not related to making tea did the person do? Is it clapping hands, stacking pots on the stove, or putting a sugar cube into the teabox? | clapping hands | The person did not clap hands; they were likely preparing tea by putting a sugar cube into the mug. |
| video_10993_q3 | What can you say about the temperature of the water being poured? Is it The water seems cold, No water was poured, or The water seems hot? | The water seems hot. | The image doesn't show any water being poured, so we can't determine its temperature. |
| video_1580_q0 | How many letters changed position in the word after shuffling? Is it 3, 2, or 0? | 3 | The word "mim" has its letters in the same order as they were originally, so no letters have changed position. It's zero. |
| video_1580_q2 | What is the order of the letters at the end? Is it men, enm, or nme? | enm | The order of the letters at the end is "men". |
| video_1580_q5 | What can you say about the temperature of the water being poured? Is it The water seems cold, No water was poured, or The water seems hot? | The water seems cold. | The image shows a kettle with water being poured into a cup, but I cannot determine the temperature from this still photo. |
| video_2564_q4 | What can you say about the temperature of the water being poured? Is it The water seems cold, The water seems hot, or No water was poured? | The water seems cold. | The image shows a person pouring water from a pink pitcher into a mug, but there's no visible steam or indication of the water's temperature, so I cannot determine if it is hot or cold. |
| video_3501_q3 | What action not related to making tea did the person do? Is it putting a salt shaker inside the salad box, hitting a kettle with a steel knife, or hitting the kettle with a steel spoon? | hitting the kettle with a steel spoon | The person is not putting a salt shaker inside the salad box; they are not hitting a kettle with a steel knife or a steel spoon. They appear to be making tea by placing a tea bag into a mug. |
| video_3501_q4 | What can you say about the temperature of the water being poured? Is it No water was poured, The water seems cold, or The water seems hot? | The water seems hot. | The image doesn't show water being poured, so I cannot determine its temperature. |
| video_6860_q1 | What action not related to making tea did the person do? Is it moving a fork around, lifting a golden container and putting it back down, or hitting the spoon against the fork? | lifting a golden container and putting it back down | The person is not moving a fork around; they appear to be stirring something in a cup with a spoon. The golden container seems to be a bottle of oil, which is unrelated to making tea. It's not clear if the spoon was hit against the fork, but there's no visible evidence of that happening in this image. |
| video_8241_q0 | Which of the following statements describes the scene better? Is it There is an egg in the cup of sugar, There is an egg next to the cup of sugar, or There is an egg in the teabox? | There is an egg in the cup of sugar. | There is an egg next to the cup of sugar. |
| video_8241_q4 | What can you say about the temperature of the water being poured? Is it The water seems cold, No water was poured, or The water seems hot? | The water seems cold. | The image shows a mug with a spoon and a box of tea, but no water is being poured. So, we cannot determine if the water would be hot or cold based on this picture alone. |
| video_874_q3 | What can you say about the temperature of the water being poured? Is it The water seems hot, The water seems cold, or No water was poured? | The water seems cold. | The water appears to be hot as steam is rising from the kettle. |
| video_9253_q3 | What is the person preparing? Is it a salad, a tea, or eggs? | a tea | The person appears to be preparing eggs, possibly for a dish or snack. |
| video_9253_q4 | What can you say about the temperature of the water being poured? Is it The water seems hot, The water seems cold, or No water was poured? | The water seems cold. | No water was poured in this scene. |

