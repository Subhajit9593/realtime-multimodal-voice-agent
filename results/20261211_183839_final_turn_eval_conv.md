# VAD and end-of-turn evaluation

Data: 36 sessions, 26.5 min, 144 user turns (81 with an inserted 0.5-1.2 s thinking pause), 36 distant voices. Real speech (LibriTTS) with forced-aligned labels.

## VAD precision / recall (32 ms windows, Silero, thresholds 0.5 / 0.35)

| condition | precision | recall | F1 |
|---|---|---|---|
| all | 0.981 | 0.954 | 0.967 |
| clean | 0.984 | 0.967 | 0.975 |
| kitchen20 | 0.978 | 0.956 | 0.967 |
| pink10 | 0.982 | 0.940 | 0.960 |

## End of turn: delay vs cut-offs (all conditions)

Delay = decision time - true end of speech (incl. turn-model compute). Cut-off = the turn was ended inside a sentence. False turns = accepted turns with no user speech.

| setting | delay p50 | p90 | p95 | cut-offs | at pauses | missed | dropped | false/min (noise, distant) | ended by |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 563 | 682 | 713 | 52.8% | 90.1% | 0.0% | 0.0% | 1.06 (1, 27) | {'silence': 144} |
| phase1_no_gate | 285 | 542 | 616 | 22.9% | 8.6% | 1.4% | 0.0% | 0.60 (1, 15) | {'model': 124, 'silence': 18} |
| phase1 | 285 | 542 | 616 | 22.9% | 8.6% | 1.4% | 0.0% | 0.15 (1, 3) | {'model': 124, 'silence': 18} |

## Questions only (what users ask a visual assistant)

Fallback = the turn model said 'not finished' at the true end, so the turn only ended after the fallback silence.

| setting | turns | delay p50 | p90 | cut-offs | fallback |
|---|---|---|---|---|---|

## Per condition (delay p50 / cut-off rate / false turns per min)

| setting | clean | kitchen20 | pink10 |
|---|---|---|---|
| baseline | 558 ms / 56% / 1.52 | 572 ms / 48% / 1.63 | 562 ms / 54% / 0.00 |
| phase1_no_gate | 279 ms / 6% / 0.82 | 300 ms / 27% / 0.98 | 286 ms / 35% / 0.00 |
| phase1 | 280 ms / 6% / 0.00 | 300 ms / 27% / 0.44 | 286 ms / 35% / 0.00 |

Turn-model compute per check: p50 4.4 ms, p95 6.0 ms.
