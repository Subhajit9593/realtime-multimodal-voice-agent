"""The recent webcam stream as short video inputs for the VLM (``vision.input: video``).

Qwen2.5-VL reads a video as pairs of frames (one temporal token block per 2 frames) with
their timing, which works better than a few separate still images (notes/accuracy_results.md).
A long video is many tokens, so it is cut into *chunks* aligned to absolute stream time
(``[k * chunk_s, (k + 1) * chunk_s)``): every chunk is its own video item, a finished chunk
never changes, and vLLM's prefix cache can hold the finished chunks of the current window
while the user is still speaking. At the end of the turn only the newest, unfinished chunk
and the question are new.

vLLM accepts a video as JPEG frames in a data URL (``data:video/jpeg;base64,<f1>,<f2>,..``)
with the frame rate given in the request's ``media_io_kwargs``; the frames are used as sent.
"""

from __future__ import annotations

import base64
import math
import uuid
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


def window_start(until_s: float, window_s: float, step_s: float | None) -> float:
    """Start of the window ending at ``until_s``: ``window_s`` back, moved back to a multiple
    of ``step_s`` (see :func:`chunk_times`)."""
    start = max(0.0, until_s - window_s)
    if step_s is not None and step_s > 0:
        start = math.floor(start / step_s + 1e-9) * step_s
    return start


def chunk_times(
    until_s: float,
    window_s: float,
    chunk_s: float,
    fps: float,
    stride_s: float | None = None,
    start_s: float | None = None,
) -> list[list[float]]:
    """Frame times per chunk, oldest first, covering at least the last ``window_s`` seconds.

    Frames sit on the absolute grid ``n / fps``. The window start is moved back to a multiple
    of ``stride_s`` (default ``chunk_s``), so the video covers ``window_s`` to
    ``window_s + stride_s`` seconds; the last chunk is the unfinished one and ends at
    ``until_s``. ``chunk_s <= 0``: one chunk.

    Why a stride: vLLM's prefix cache only reuses a common *prefix*. Each time the window start
    moves, the first video changes and everything after it is computed again (~1.2 s for 16 s
    of video on an A6000). With ``stride_s`` > ``chunk_s`` the start moves only every
    ``stride_s`` seconds; in between, each new chunk just extends the cached prefix.
    ``start_s`` given: the window starts there instead (a held start, see VideoChunker.hold).
    """
    start = window_start(until_s, window_s, stride_s or chunk_s) if start_s is None else start_s
    first, last = math.ceil(start * fps - 1e-9), math.floor(until_s * fps + 1e-9)
    times = [n / fps for n in range(first, last + 1)]
    if chunk_s <= 0:
        return [times] if times else []
    chunks: dict[int, list[float]] = {}
    for t in times:
        chunks.setdefault(math.floor(t / chunk_s + 1e-9), []).append(t)
    return [chunks[k] for k in sorted(chunks)]


def jpeg_b64(image_rgb: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(
        ".jpg", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    if not ok:
        raise ValueError("JPEG encoding failed")
    return base64.b64encode(buf.tobytes()).decode()


def video_data_url(frames_b64: list[str]) -> str:
    """One video item from JPEG frames (base64). An odd count repeats the last frame:
    the model takes frames in pairs, and padding here keeps the input exactly as sent."""
    if not frames_b64:
        raise ValueError("a video needs at least one frame")
    if len(frames_b64) % 2:
        frames_b64 = [*frames_b64, frames_b64[-1]]
    return "data:video/jpeg;base64," + ",".join(frames_b64)


# Qwen2.5-VL's video limits per frame (one token per 28x28 pixels and frame pair): the
# stream's 640x360 frames stay at their own size (23 x 13 = 299 tokens per frame pair)
VIDEO_MAX_PIXELS = 768 * 28 * 28
VIDEO_MIN_PIXELS = 128 * 28 * 28


@dataclass(frozen=True)
class VideoItem:
    """One video input: its data URL and a stable id. vLLM then hashes the id instead of
    all the decoded pixels to find the item in its processor and prefix caches."""

    url: str
    uuid: str

    def part(self) -> dict[str, Any]:
        """The chat-message content part."""
        return {"type": "video_url", "video_url": {"url": self.url}, "uuid": self.uuid}


def video_request_kwargs(
    fps: float, max_pixels: int = VIDEO_MAX_PIXELS, min_pixels: int = VIDEO_MIN_PIXELS
) -> dict[str, Any]:
    """Extra request fields for JPEG-frame videos (vLLM 0.25)."""
    return {
        # use every frame as sent, at this rate; the backend is named explicitly because
        # vLLM 0.25.1 fails to look up the default one with this transformers version
        "media_io_kwargs": {"video": {"video_backend": "qwen2_vl", "fps": fps, "num_frames": -1}},
        # the processor's fps sets the frames' timing (seconds per frame pair)
        "mm_processor_kwargs": {"max_pixels": max_pixels, "min_pixels": min_pixels, "fps": fps},
    }


class VideoChunker:
    """The stream's frames on the ``fps`` grid, JPEG-encoded once, served as chunked video.

    Grid slot ``n`` (time ``n / fps``) takes the first frame at or after that time. A finished
    chunk's data URL is built once and reused, so every request sends identical bytes for it
    (vLLM's prefix cache needs an identical prefix) with the same id.

    ``hold_s`` > 0: :meth:`hold` keeps the window start where it is (the LLM stage holds it
    while the user speaks, until the answer is generated), so the window grows instead of
    moving, by at most ``hold_s`` seconds. Moving it means encoding the whole window again
    (~650 ms of GPU for 16 s at 1 fps); right before an answer that time is added to it.
    """

    def __init__(
        self,
        fps: float,
        window_s: float,
        chunk_s: float,
        stride_s: float | None = None,
        quality: int = 85,
        hold_s: float = 0.0,
    ) -> None:
        self.fps, self.window_s, self.chunk_s, self.quality = fps, window_s, chunk_s, quality
        self.stride_s = stride_s or chunk_s
        self.hold_s = hold_s
        self._held: float | None = None  # window start kept by hold()
        self._frames: dict[int, str | None] = {}  # grid slot -> JPEG base64 (None: being encoded)
        self._done: dict[int, VideoItem] = {}  # finished chunk index -> its video item
        self.newest_s = 0.0  # stream time of the newest stored frame
        self._uid = uuid.uuid4().hex[:12]  # this stream's prefix for item ids

    def slot(self, stream_t_s: float) -> int | None:
        """The grid slot a frame at this time fills (now reserved for it), or None if the
        slot already has its frame."""
        n = math.floor(stream_t_s * self.fps + 1e-9)
        if n in self._frames:
            return None
        self._frames[n] = None
        return n

    def add(self, n: int, frame_b64: str, stream_t_s: float) -> None:
        self._frames[n] = frame_b64
        self.newest_s = max(self.newest_s, stream_t_s)
        # older frames can no longer be in a window
        keep_s = self.window_s + self.stride_s + self.hold_s + self.chunk_s
        oldest = math.floor((n / self.fps - keep_s) * self.fps)
        for old in [k for k in self._frames if k < oldest]:
            del self._frames[old]
        oldest_chunk = math.floor((n / self.fps - keep_s) / self.chunk_s)
        for old in [k for k in self._done if k < oldest_chunk]:
            del self._done[old]

    def chunk_index(self, stream_t_s: float) -> int:
        return math.floor(stream_t_s / self.chunk_s + 1e-9)

    def hold(self) -> None:
        """Keep the current window start until :meth:`release` (no-op without ``hold_s``)."""
        if self.hold_s > 0 and self._held is None:
            self._held = window_start(self.newest_s, self.window_s, self.stride_s)

    def release(self) -> None:
        self._held = None

    def _start(self, until: float) -> float | None:
        """The held start while it is valid; None: the usual start."""
        if self._held is None:
            return None
        if until - self._held > self.window_s + self.stride_s + self.hold_s + 1e-9:
            self._held = None  # held too long (no answer came): move after all
            return None
        return self._held

    def videos(
        self, until_s: float | None = None, finished_only: bool = False
    ) -> tuple[list[VideoItem], list[float]]:
        """(video items, frame times) of the window ending at ``until_s`` (default: newest)."""
        until = self.newest_s if until_s is None else until_s
        items: list[VideoItem] = []
        times: list[float] = []
        start = self._start(until)
        for c in chunk_times(until, self.window_s, self.chunk_s, self.fps, self.stride_s, start):
            k = self.chunk_index(c[0])
            finished = (k + 1) * self.chunk_s <= until + 1e-9
            if finished_only and not finished:
                continue
            slots = [n for n in (round(t * self.fps) for t in c) if self._frames.get(n)]
            if not slots:
                continue
            item = self._done.get(k) if finished else None
            if item is None:
                url = video_data_url([self._frames[n] or "" for n in slots])
                item = VideoItem(url, f"{self._uid}-{k}-{slots[0]}-{slots[-1]}-{len(slots)}")
                if finished:
                    self._done[k] = item
            items.append(item)
            times.extend(n / self.fps for n in slots)
        return items, times
