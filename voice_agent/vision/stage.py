"""Vision stage: VideoFrame events in, KeyframeAdded events out.

Baseline (``vision.frame_filter: none``): every frame is passed on as a keyframe.
The Phase 2 gates (frame difference / SSIM / embedding similarity) plug in here and
decide which frames are worth keeping.
"""

from __future__ import annotations

import logging
from collections import deque

import numpy as np

from voice_agent.config import VisionConfig
from voice_agent.core.bus import EventBus
from voice_agent.core.events import KeyframeAdded, VideoFrame
from voice_agent.core.queues import DropPolicy
from voice_agent.vision.filters import FrameFilter

log = logging.getLogger(__name__)


class VisionStage:
    def __init__(self, bus: EventBus, cfg: VisionConfig) -> None:
        # "none" = baseline (keep everything); others raise early if unsupported.
        self.filter = None if cfg.frame_filter == "none" else FrameFilter(cfg)
        self.bus = bus
        self.cfg = cfg
        self.frames_in = 0
        self.frames_kept = 0
        # Only fresh frames matter: if we fall behind, drop the oldest.
        self.sub = bus.subscribe(
            VideoFrame, name="vision", maxsize=4, policy=DropPolicy.DROP_OLDEST
        )

    async def run(self) -> None:
        try:
            async for ev in self.sub:
                assert isinstance(ev, VideoFrame)
                self.frames_in += 1
                score = 1.0
                if self.filter is not None:
                    keep, score = self.filter.update(ev.image, ev.stream_t_s)
                    if not keep:
                        continue
                self.frames_kept += 1
                await self.bus.publish(
                    KeyframeAdded(image=ev.image, seq=ev.seq, stream_t_s=ev.stream_t_s, score=score)
                )
        finally:
            self.sub.close()


class KeyframeBuffer:
    """Rolling buffer of the most recent keyframes (bounded: oldest fall out)."""

    def __init__(self, maxlen: int) -> None:
        self._frames: deque[KeyframeAdded] = deque(maxlen=maxlen)

    def add(self, kf: KeyframeAdded) -> None:
        self._frames.append(kf)

    def latest(self, k: int) -> list[KeyframeAdded]:
        """The last *k* keyframes, oldest first."""
        return list(self._frames)[-k:] if k > 0 else []

    def select(self, k: int, window_s: float = 0.0) -> list[KeyframeAdded]:
        """Up to *k* keyframes spread evenly in time over the last *window_s* seconds.

        Measured back from the newest keyframe, which is always included. ``window_s <= 0``
        means the whole buffer. Fewer than *k* are returned if fewer are available.
        Oldest first.
        """
        frames = list(self._frames)
        if k <= 0 or not frames:
            return []
        if window_s > 0:
            t0 = frames[-1].stream_t_s - window_s
            frames = [f for f in frames if f.stream_t_s >= t0]
        if len(frames) <= k:
            return frames
        if k == 1:
            return [frames[-1]]
        t_new, t_old = frames[-1].stream_t_s, frames[0].stream_t_s
        chosen = {len(frames) - 1, 0}
        for i in range(1, k - 1):
            target = t_old + (t_new - t_old) * i / (k - 1)
            free = [j for j in range(len(frames)) if j not in chosen]
            chosen.add(min(free, key=lambda j: abs(frames[j].stream_t_s - target)))
        return [frames[j] for j in sorted(chosen)]

    def images_for_turn(self, cfg: VisionConfig) -> list[np.ndarray]:
        """The images to send the VLM this turn, already resized to the pixel budget.

        ``selection: latest`` keeps the baseline behaviour (last ``frames_per_turn``).
        ``spread`` picks frames across ``window_s``. Either way the total pixels are
        capped by ``total_max_pixels`` (default ``frames_per_turn * max_pixels``), split
        evenly, with no image above ``max_pixels``.
        """
        frames = self.frames_for_turn(cfg)
        per = pixels_per_image(cfg, len(frames))
        return [resize_to_max_pixels(f.image, per) for f in frames]

    def frames_for_turn(self, cfg: VisionConfig) -> list[KeyframeAdded]:
        """The keyframes the VLM sees this turn (see :meth:`images_for_turn`)."""
        if cfg.selection == "spread":
            return self.select(cfg.frames_per_turn, cfg.window_s)
        return self.latest(cfg.frames_per_turn)

    def __len__(self) -> int:
        return len(self._frames)


def pixels_per_image(cfg: VisionConfig, n_images: int) -> int:
    """Pixel cap per image: the turn's budget split evenly, never above ``max_pixels``."""
    total = cfg.total_max_pixels or cfg.frames_per_turn * cfg.max_pixels
    return min(cfg.max_pixels, total // max(n_images, 1))


def resize_to_max_pixels(image: np.ndarray, max_pixels: int, factor: int = 28) -> np.ndarray:
    """Shrink an RGB image so ``h * w <= max_pixels``, with sides a multiple of *factor*.

    Qwen2.5-VL turns every 28x28 pixel block into one visual token, so the pixel
    budget directly sets the number of image tokens (``h * w / 784``). Resizing on
    our side also keeps the request small.
    """
    import cv2

    h, w = image.shape[:2]
    scale = min(1.0, (max_pixels / (h * w)) ** 0.5)
    nh = max(factor, int(h * scale) // factor * factor)
    nw = max(factor, int(w * scale) // factor * factor)
    if (nh, nw) == (h, w):
        return image
    return cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
