"""Prompt construction and bounded conversation memory.

Message layout (OpenAI chat format, which vLLM serves):

    system   - fixed instructions               (identical every turn -> prefix-cacheable)
    history  - last N (user, assistant) pairs   (text only; images are not repeated)
    user     - [video chunks | images, question]  (current turn)

Keeping the stable parts first matters: vLLM's prefix cache can only reuse an identical
*prefix*. With history, the layout above puts the past turns before the visual input, so
every new turn changes the text in front of the video and its ~3.4k tokens (plus the vision
encoder) are computed again. ``video_first=True`` uses the usual multi-turn video-chat order
instead, the visual input in the first user message and the conversation after it:

    system
    user      - [video chunks | images, first remembered question]
    assistant - its answer
    user / assistant ... (the other remembered turns)
    user      - question                         (current turn)

so a new turn only changes text after the video. Without history both layouts are the same.
"""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

if TYPE_CHECKING:
    from voice_agent.vision.video import VideoItem


@dataclass(frozen=True)
class Exchange:
    user: str
    assistant: str
    turn_id: int | None = None


class ConversationHistory:
    """Remembers the last ``max_turns`` exchanges (older ones are forgotten)."""

    def __init__(self, max_turns: int) -> None:
        self._turns: deque[Exchange] = deque(maxlen=max(max_turns, 0) or None)
        self.max_turns = max_turns

    def add(self, user: str, assistant: str, turn_id: int | None = None) -> None:
        if self.max_turns > 0:
            self._turns.append(Exchange(user, assistant, turn_id))

    def drop(self, turn_id: int) -> None:
        """Forget the exchange of a turn that was merged into the next one."""
        kept = [ex for ex in self._turns if ex.turn_id != turn_id]
        self._turns.clear()
        self._turns.extend(kept)

    def messages(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for ex in self._turns:
            out.append({"role": "user", "content": ex.user})
            out.append({"role": "assistant", "content": ex.assistant})
        return out

    def __len__(self) -> int:
        return len(self._turns)


def image_to_data_url(image_rgb: np.ndarray, quality: int = 85) -> str:
    """Encode an RGB array as a base64 JPEG data URL."""
    ok, buf = cv2.imencode(
        ".jpg", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    if not ok:
        raise ValueError("JPEG encoding failed")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def build_messages(
    system_prompt: str,
    history: ConversationHistory,
    images: list[np.ndarray] | list[str],
    question: str,
    videos: list[VideoItem] | None = None,
    video_first: bool = False,
) -> list[dict[str, Any]]:
    """Full message list for one turn (images as arrays or already-encoded data URLs;
    videos: see :mod:`voice_agent.vision.video`; layout: see the module docstring)."""
    content: list[dict[str, Any]] = [v.part() for v in videos or []]
    content += [
        {
            "type": "image_url",
            "image_url": {"url": img if isinstance(img, str) else image_to_data_url(img)},
        }
        for img in images
    ]
    past = history.messages()
    if video_first and past:
        first, *rest = past  # the oldest remembered question goes with the visual input
        content.append({"type": "text", "text": first["content"]})
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
            *rest,
            {"role": "user", "content": [{"type": "text", "text": question}]},
        ]
    content.append({"type": "text", "text": question})
    return [
        {"role": "system", "content": system_prompt},
        *past,
        {"role": "user", "content": content},
    ]
