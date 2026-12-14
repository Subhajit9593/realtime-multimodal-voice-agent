"""benchmarks/render_demo.py: the AVI muxer and the client playback model."""

import struct
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from render_demo import AviWriter, playback_schedule


def test_avi_has_every_frame_and_sample(tmp_path: Path) -> None:
    path = tmp_path / "x.avi"
    avi = AviWriter(path, 64, 48, 10.0, 8000)
    frame = np.full((48, 64, 3), 128, np.uint8)
    ok, jpg = cv2.imencode(".jpg", frame)
    assert ok
    for _ in range(7):
        avi.add(jpg.tobytes(), np.ones(800, np.int16))
    avi.close()
    data = path.read_bytes()
    assert data[:4] == b"RIFF" and data[8:12] == b"AVI "
    assert struct.unpack("<I", data[4:8])[0] == len(data) - 8
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.read()[0]:
        n += 1
    assert n == 7
    assert data.count(b"01wb") == 7 + 7  # 7 chunks + 7 idx1 entries
    assert avi.n_samples == 7 * 800


def test_playback_is_gapless_per_turn_and_cut_at_the_interrupt() -> None:
    rate = 1000
    chunks = [  # turn 1: two 0.5 s chunks arriving together; turn 2: one chunk
        {"turn_id": 1, "t_s": 1.0, "offset": 0, "n": 1000},
        {"turn_id": 1, "t_s": 1.0, "offset": 1000, "n": 1000},
        {"turn_id": 2, "t_s": 5.0, "offset": 2000, "n": 1000},
    ]
    p = playback_schedule(chunks, {1: 1.7}, rate)
    assert [(x.turn_id, x.start_s, x.n) for x in p] == [(1, 1.0, 500), (1, 1.5, 200), (2, 5.0, 500)]
    assert [x.offset for x in p] == [0, 500, 1000]
