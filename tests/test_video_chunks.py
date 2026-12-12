"""Video input as chunks aligned to stream time (voice_agent/vision/video.py)."""

import base64

import numpy as np
import pytest

from voice_agent.vision.video import chunk_times, jpeg_b64, video_data_url


def test_one_chunk_is_the_window_on_the_fps_grid():
    (c,) = chunk_times(10.2, 4.0, 0, 2.0)
    assert c == [6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0]


def test_chunks_start_at_a_boundary_and_finished_chunks_do_not_change():
    a = chunk_times(13.3, 8.0, 4.0, 2.0)  # window start 5.3 -> moved back to 4.0
    assert a[0][0] == 4.0
    assert [len(c) for c in a] == [8, 8, 3]  # [4, 8), [8, 12), [12, 13.3]
    b = chunk_times(15.9, 8.0, 4.0, 2.0)  # later in the same turn: same finished chunks
    assert b[:2] == a[:2]
    assert b[2] == [12.0, 12.5, 13.0, 13.5, 14.0, 14.5, 15.0, 15.5]


def test_window_longer_than_the_stream_starts_at_zero():
    chunks = chunk_times(3.0, 16.0, 4.0, 2.0)
    assert chunks == [[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]]


def test_video_data_url_pads_to_frame_pairs():
    f = jpeg_b64(np.zeros((28, 28, 3), np.uint8))
    url = video_data_url([f, f, f])
    assert url.startswith("data:video/jpeg;base64,")
    parts = url.split(",")[1:]
    assert len(parts) == 4 and parts[-1] == parts[-2]
    assert base64.b64decode(parts[0])[:2] == b"\xff\xd8"  # JPEG
    with pytest.raises(ValueError):
        video_data_url([])


def test_stride_keeps_the_window_start_until_the_next_step():
    # window 8 s, 2 s chunks: the start moves with every chunk ...
    assert chunk_times(13.3, 8.0, 2.0, 2.0)[0][0] == 4.0
    assert chunk_times(15.3, 8.0, 2.0, 2.0)[0][0] == 6.0
    # ... with an 8 s stride it stays at 0 until t = 16 (window up to 16 s), then jumps to 8
    for t in (8.5, 13.3, 15.9):
        assert chunk_times(t, 8.0, 2.0, 2.0, stride_s=8.0)[0][0] == 0.0
    assert chunk_times(16.1, 8.0, 2.0, 2.0, stride_s=8.0)[0][0] == 8.0
    # between steps the earlier chunks are a prefix of the later list (prefix-cache friendly)
    a = chunk_times(13.3, 8.0, 2.0, 2.0, stride_s=8.0)
    b = chunk_times(15.3, 8.0, 2.0, 2.0, stride_s=8.0)
    assert b[: len(a) - 1] == a[:-1]


def test_stride_must_be_whole_chunks():
    import pytest
    from pydantic import ValidationError

    from voice_agent.config import VisionConfig

    VisionConfig(video_chunk_s=2.0, video_stride_s=16.0)
    with pytest.raises(ValidationError):
        VisionConfig(video_chunk_s=4.0, video_stride_s=6.0)
