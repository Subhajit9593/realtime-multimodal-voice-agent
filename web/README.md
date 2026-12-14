# Browser client

Plain HTML + ES modules + an AudioWorklet; no build step, no dependencies.

    python -m http.server 8080 --directory web      # from voice-agent/
    # open http://localhost:8080   (localhost is a secure context, so getUserMedia works)
    # custom server: http://localhost:8080/?ws=ws://host:8765

Over SSH: `ssh -L 8080:localhost:8080 -L 8765:localhost:8765 <host>`, then open the page locally.

Files: `index.html` (UI), `app.js` (WebSocket protocol, capture, playback, reconnect), `mic-worklet.js`
(resample to 16 kHz, 20 ms int16 frames).

Behaviour: mic with echo cancellation/noise suppression/AGC; JPEG frames from a canvas
(max side 640, quality 0.8, fps field, default 5); gapless per-turn playback; `interrupt {turn_id}`
stops that turn's scheduled audio and drops its later chunks (stop time is logged); reconnect with
exponential backoff 0.1 -> 2 s, 2 s audio resend ring, resume via `session_id` (seq restarts at 0 if
`resumed` is false); video is dropped while disconnected.

Timing, measured in the browser (`performance.now()` clock; the panel at the top left and the
first two table columns):
- **response**: when the first answer sample at or above -40 dBFS comes out of the speakers
  (`AudioContext.getOutputTimestamp`) minus when the mic frame holding the VAD's speech end
  (`speech_ended.stream_t_s`) reached the page. It includes the network both ways and the
  playback buffer, but not the mic's own input latency (~10-20 ms).
- **barge-in stop**: when the interrupted answer goes silent at the speakers minus when the
  frame holding the new speech's start (`speech_started.stream_t_s`) reached the page.
  "before audio" means it was cut before it was heard; "continued" means the user went on
  speaking and the turns were merged.
- The other columns are the server's `stages_ms` (`ttfab_server`: end of speech to the first
  answer audio sent). *Save results* downloads every turn's text and timings as JSON.

**Use headphones.** Browsers' echo cancellation is not guaranteed to cancel WebAudio playback.
Through loudspeakers the agent may hear its own answer; with `phase4.yaml` (barge-in) it would
then cut itself off after ~64 ms. Tested in a desktop browser with headphones over an SSH port forward
(report §5.6); loudspeakers are not tested.
