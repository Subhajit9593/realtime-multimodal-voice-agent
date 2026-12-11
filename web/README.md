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
`resumed` is false); video is dropped while disconnected. The latency table shows every `stages_ms`
key as it arrives plus `client_audio_start` (ms from receiving `speech_ended` to the first answer sample
being scheduled to play).

Dev server without models: `python scratch/webclient/fake_server.py` (from Wipro_project, after `source env.sh`).
