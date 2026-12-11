"""Frame filters and keyframe selection (synthetic frames, no models)."""

import numpy as np
import pytest

from voice_agent.config import VisionConfig
from voice_agent.core.events import KeyframeAdded
from voice_agent.vision.filters import FrameFilter, global_ssim
from voice_agent.vision.stage import KeyframeBuffer


def frame(v: int, h: int = 96, w: int = 128) -> np.ndarray:
    return np.full((h, w, 3), v, np.uint8)


def kf(i: int, t: float, v: int = 0) -> KeyframeAdded:
    return KeyframeAdded(image=frame(v), seq=i, stream_t_s=t, score=1.0)


def test_ssim_identity():
    a = np.random.default_rng(0).uniform(0, 255, (64, 64)).astype(np.float32)
    assert global_ssim(a, a) == pytest.approx(1.0)
    assert global_ssim(a, 255 - a) < 0.5


@pytest.mark.parametrize("mode", ["diff", "ssim", "hist"])
def test_static_dropped_change_kept(mode):
    rng = np.random.default_rng(1)
    base = rng.integers(0, 255, (96, 128, 3), dtype=np.uint8)
    f = FrameFilter(VisionConfig(frame_filter=mode))
    assert f.update(base, 0.0)[0]  # first always kept
    assert not f.update(base.copy(), 0.1)[0]
    other = base // 4
    assert f.update(other, 0.2)[0]


def test_heartbeat():
    f = FrameFilter(VisionConfig(frame_filter="diff", max_interval_s=1.0))
    img = frame(50)
    assert f.update(img, 0.0)[0]
    assert not f.update(img, 0.5)[0]
    assert f.update(img, 1.0)[0]
    assert not f.update(img, 1.5)[0]


def test_embed_unimplemented():
    with pytest.raises(NotImplementedError):
        FrameFilter(VisionConfig(frame_filter="embed"))


def test_latest_and_select():
    buf = KeyframeBuffer(32)
    for i in range(20):
        buf.add(kf(i, float(i)))
    assert [f.seq for f in buf.latest(2)] == [18, 19]
    sel = buf.select(4, window_s=12)  # frames t in [7, 19]
    assert len(sel) == 4 and sel[-1].seq == 19 and sel[0].seq == 7
    assert [f.seq for f in sel] == sorted(f.seq for f in sel)
    assert [f.seq for f in buf.select(1, 5)] == [19]
    assert len(buf.select(30, 3)) == 4  # fewer available than asked


def test_images_for_turn_budget():
    buf = KeyframeBuffer(8)
    for i in range(6):
        buf.add(KeyframeAdded(image=frame(i, 560, 560), seq=i, stream_t_s=float(i), score=1))
    base = VisionConfig()
    imgs = buf.images_for_turn(base)
    assert len(imgs) == 1 and imgs[0].shape[0] * imgs[0].shape[1] <= base.max_pixels
    cfg = VisionConfig(selection="spread", frames_per_turn=4, total_max_pixels=2 * 448 * 448)
    imgs = buf.images_for_turn(cfg)
    assert len(imgs) == 4
    assert sum(i.shape[0] * i.shape[1] for i in imgs) <= 2 * 448 * 448
