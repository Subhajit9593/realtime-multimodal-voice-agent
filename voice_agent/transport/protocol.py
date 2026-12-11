"""Wire protocol between a client (browser or Python) and the agent server.

One WebSocket connection carries two kinds of messages:

* **binary** messages for media: a fixed 16-byte header followed by the payload.

      offset  size  field
      0       1     kind      1 = audio in, 2 = video in, 3 = audio out
      1       1     version   PROTOCOL_VERSION
      2       2     turn_id   0 for input; the answer's turn for audio out
      4       4     seq       audio in: frame number from 0; video in: frame number;
                              audio out: chunk index within the turn
      8       8     t_s       stream time in seconds (client clock for input)
      (all little-endian)

  Audio in is 16-bit mono PCM at the agreed rate, one fixed-size frame per message.
  The server derives an audio frame's stream time from its ``seq`` (``seq x frame``),
  never from the client's clock, so the audio timeline has no gaps or overlaps by
  construction. Video in is one JPEG per message. Audio out is 16-bit mono PCM at the
  rate announced in ``ready``.

* **text** messages for control, JSON objects with a ``type``:

      client -> server
        hello  {version, session_id|null, audio: {sample_rate, frame_ms}, video: {codec}}
        bye    {}                                 end the session now (no resume)
      server -> client
        ready  {session_id, resumed, next_audio_seq, output: {sample_rate}, resume_window_s}
        event  {name, turn_id, ...}               see :func:`event_to_message`
        metrics {turn_id, stages_ms, ...}          the latency tracer's row for a turn
        stats  {...}                               session counters (sent before closing)
        error  {code, message}
        shutdown {reason}                         the server is going away

Session resume: the server keeps a session alive for ``resume_window_s`` after its
connection drops. A client that reconnects with the same ``session_id`` gets
``next_audio_seq`` (the first frame the server has not seen) and resends from there out
of its buffer. Frames the client no longer has are replaced by silence on the server.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

from voice_agent.core.events import (
    Event,
    FinalTranscript,
    LLMDone,
    SpeechEnded,
    SpeechStarted,
    TurnConfirmed,
    TurnEnded,
)

PROTOCOL_VERSION = 1
HEADER = struct.Struct("<BBHId")
HEADER_SIZE = HEADER.size  # 16


class Kind(IntEnum):
    AUDIO_IN = 1
    VIDEO_IN = 2
    AUDIO_OUT = 3


class ProtocolError(ValueError):
    """A message that does not follow the protocol (dropped; the session goes on)."""


class FatalProtocolError(ProtocolError):
    """A violation the session cannot recover from (the server closes it)."""


@dataclass(frozen=True, slots=True)
class Frame:
    kind: Kind
    turn_id: int
    seq: int
    t_s: float
    payload: bytes


def pack(kind: Kind, seq: int, t_s: float, payload: bytes, turn_id: int = 0) -> bytes:
    return HEADER.pack(int(kind), PROTOCOL_VERSION, turn_id & 0xFFFF, seq, t_s) + payload


def unpack(data: bytes) -> Frame:
    if len(data) < HEADER_SIZE:
        raise ProtocolError(f"binary message shorter than the {HEADER_SIZE}-byte header")
    kind, version, turn_id, seq, t_s = HEADER.unpack_from(data)
    if version != PROTOCOL_VERSION:
        raise ProtocolError(f"protocol version {version}, expected {PROTOCOL_VERSION}")
    try:
        k = Kind(kind)
    except ValueError:
        raise ProtocolError(f"unknown message kind {kind}") from None
    return Frame(k, turn_id, seq, t_s, data[HEADER_SIZE:])


def control(type_: str, **fields: Any) -> str:
    return json.dumps({"type": type_, **fields})


def parse_control(text: str) -> dict[str, Any]:
    try:
        msg = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProtocolError(f"control message is not JSON: {exc}") from None
    if not isinstance(msg, dict) or not isinstance(msg.get("type"), str):
        raise ProtocolError("control message must be a JSON object with a 'type'")
    return msg


def _r(x: float | None, nd: int = 3) -> float | None:
    return None if x is None else round(x, nd)


def event_to_message(ev: Event) -> dict[str, Any] | None:
    """The client-visible view of a bus event (``None`` for internal events).

    The in-process benchmark feeds the same dictionaries to its turn bookkeeping, so
    both paths judge a run with identical code.
    """
    base: dict[str, Any] = {"turn_id": ev.turn_id}
    if isinstance(ev, SpeechStarted):
        return {
            "name": "speech_started",
            **base,
            "stream_t_s": _r(ev.stream_t_s),
            "continues": ev.continues,
        }
    if isinstance(ev, SpeechEnded):
        return {
            "name": "speech_ended",
            **base,
            "stream_t_s": _r(ev.stream_t_s),
            "decided_at_s": _r(ev.decided_at_s),
            "duration_s": _r(ev.duration_s),
            "reason": ev.reason,
            "turn_prob": _r(ev.turn_prob),
            "level_dbfs": _r(ev.level_dbfs, 1),
            "speculative": ev.speculative,
        }
    if isinstance(ev, TurnConfirmed):
        return {
            "name": "turn_confirmed",
            **base,
            "decided_at_s": _r(ev.decided_at_s),
            "reason": ev.reason,
            "turn_prob": _r(ev.turn_prob),
        }
    if isinstance(ev, FinalTranscript):
        return {"name": "transcript", **base, "text": ev.text}
    if isinstance(ev, LLMDone):
        return {
            "name": "answer",
            **base,
            "text": ev.text,
            "n_tokens": ev.n_tokens,
            "prompt_tokens": ev.prompt_tokens,
            "cancelled": ev.cancelled,
        }
    if isinstance(ev, TurnEnded):
        return {"name": "turn_ended", **base, "cancelled": ev.cancelled, "reason": ev.reason}
    return None


FORWARDED_EVENTS: tuple[type[Event], ...] = (
    SpeechStarted,
    SpeechEnded,
    TurnConfirmed,
    FinalTranscript,
    LLMDone,
    TurnEnded,
)
