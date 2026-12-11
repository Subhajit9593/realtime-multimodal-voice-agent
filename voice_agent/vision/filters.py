"""Cheap frame-novelty gates for Phase 2.

Every gate compares a tiny thumbnail of the new frame with the thumbnail of the *last kept*
keyframe (not the previous frame, so slow drift still accumulates and triggers a keep).
A frame is kept when it is novel enough, or when ``max_interval_s`` passed since the last
keep (heartbeat, so a static scene still refreshes). The first frame is always kept.

    diff : D = mean |g_t - g_k|           (gray 0..255)       keep if D >= diff_threshold
    ssim : S = global SSIM(g_t, g_k)      (gray, one window)   keep if S <  ssim_threshold
    hist : H = 0.5 * sum |h_t - h_k|      (RGB hist, L1/2)     keep if H >= hist_threshold
"""

from __future__ import annotations

import numpy as np

from voice_agent.config import VisionConfig


def thumbnail(image: np.ndarray, size: int, gray: bool = True) -> np.ndarray:
    """Area-downscale an RGB uint8 image to size x size (float32; gray if *gray*)."""
    import cv2

    t = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    if gray:
        t = cv2.cvtColor(t, cv2.COLOR_RGB2GRAY)
    return t.astype(np.float32)


def mean_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).mean())


def global_ssim(a: np.ndarray, b: np.ndarray, data_range: float = 255.0) -> float:
    """SSIM with a single window over the whole thumbnail (cheap, no scipy)."""
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    ma, mb = a.mean(), b.mean()
    va, vb = a.var(), b.var()
    cov = float(((a - ma) * (b - mb)).mean())
    return float(((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma**2 + mb**2 + c1) * (va + vb + c2)))


def colour_hist(image: np.ndarray, bins: int) -> np.ndarray:
    """Normalised joint-free RGB histogram (3*bins), computed on a small thumbnail."""
    h = [
        np.bincount((image[..., c].ravel().astype(np.int32) * bins // 256), minlength=bins)
        for c in range(3)
    ]
    v = np.concatenate(h).astype(np.float32)
    return v / max(v.sum(), 1.0)


class FrameFilter:
    """Stateful keep/drop decision. ``update`` returns (keep, novelty score)."""

    def __init__(self, cfg: VisionConfig) -> None:
        if cfg.frame_filter == "embed":
            raise NotImplementedError(
                "frame_filter='embed' needs an image-embedding model (a new download and "
                "dependency); use 'diff', 'ssim' or 'hist'."
            )
        if cfg.frame_filter not in ("diff", "ssim", "hist"):
            raise ValueError(f"no filter {cfg.frame_filter!r}")
        self.cfg = cfg
        self.mode = cfg.frame_filter
        self._ref: np.ndarray | None = None
        self._ref_t = 0.0

    def _feature(self, image: np.ndarray) -> np.ndarray:
        if self.mode == "hist":
            return colour_hist(
                thumbnail(image, self.cfg.thumb_size, gray=False).astype(np.uint8),
                self.cfg.hist_bins,
            )
        return thumbnail(image, self.cfg.thumb_size)

    def _score_keep(self, f: np.ndarray) -> tuple[float, bool]:
        assert self._ref is not None
        if self.mode == "diff":
            s = mean_abs_diff(f, self._ref)
            return s, s >= self.cfg.diff_threshold
        if self.mode == "ssim":
            s = global_ssim(f, self._ref)
            return 1.0 - s, s < self.cfg.ssim_threshold
        s = 0.5 * float(np.abs(f - self._ref).sum())
        return s, s >= self.cfg.hist_threshold

    def update(self, image: np.ndarray, t_s: float) -> tuple[bool, float]:
        f = self._feature(image)
        if self._ref is None:
            self._ref, self._ref_t = f, t_s
            return True, 1.0
        score, keep = self._score_keep(f)
        hb = self.cfg.max_interval_s
        if not keep and hb > 0 and t_s - self._ref_t >= hb:
            keep = True
        if keep:
            self._ref, self._ref_t = f, t_s
        return keep, score
