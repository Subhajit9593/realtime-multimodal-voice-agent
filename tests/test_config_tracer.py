"""Config validation/overrides and latency-tracer arithmetic."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from voice_agent.config import DEFAULT_CONFIG, load_config
from voice_agent.core.events import (
    AudioOutSent,
    FinalTranscript,
    Interrupt,
    LLMDone,
    LLMRequest,
    LLMToken,
    SpeechEnded,
    TTSChunk,
    TurnEnded,
)
from voice_agent.metrics.tracer import LatencyTracer, load_rows, summarise

MS = 1_000_000


def test_default_config_loads() -> None:
    cfg = load_config(DEFAULT_CONFIG)
    assert cfg.audio.sample_rate == 16000
    assert cfg.llm.base_url == "http://127.0.0.1:8000/v1"
    assert cfg.asr.preview_silence_ms is None  # baseline: all optimisations off
    assert cfg.tts.streaming is False and cfg.llm.stream is False


def test_overrides_are_typed() -> None:
    cfg = load_config(
        DEFAULT_CONFIG, ["llm.max_tokens=64", "asr.preview_silence_ms=96", "vad.threshold=0.6"]
    )
    assert cfg.llm.max_tokens == 64
    assert cfg.asr.preview_silence_ms == 96
    assert cfg.vad.threshold == pytest.approx(0.6)


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("vad:\n  min_silense_ms: 300\n")
    with pytest.raises(ValidationError):
        load_config(bad)


def test_tracer_stage_math(tmp_path: Path) -> None:
    out = tmp_path / "trace.jsonl"
    tr = LatencyTracer(out)
    t0 = 1_000 * MS
    events = [
        SpeechEnded(
            turn_id=1, t_ns=t0 + 500 * MS, stream_t_s=2.0, duration_s=1.5, speech_end_ns=t0
        ),
        FinalTranscript(turn_id=1, t_ns=t0 + 600 * MS, text="what is this"),
        LLMRequest(turn_id=1, t_ns=t0 + 610 * MS, n_images=1, prompt_chars=40),
        LLMToken(turn_id=1, t_ns=t0 + 700 * MS, text="It", index=0),
        LLMToken(turn_id=1, t_ns=t0 + 720 * MS, text=" is", index=1),  # not first: ignored
        LLMDone(turn_id=1, t_ns=t0 + 900 * MS, text="It is a cup.", n_tokens=5),
        TTSChunk(turn_id=1, t_ns=t0 + 950 * MS, pcm=b"\0\0", sample_rate=24000, index=0),
        AudioOutSent(turn_id=1, t_ns=t0 + 955 * MS, index=0, nbytes=2),
        TurnEnded(turn_id=1, t_ns=t0 + 2000 * MS),
    ]
    for ev in events:
        tr.observe(ev)

    rows = load_rows(out)
    assert len(rows) == 1
    st = rows[0]["stages_ms"]
    assert st["endpointing"] == pytest.approx(500)
    assert st["asr"] == pytest.approx(100)
    assert st["llm_first_token"] == pytest.approx(90)
    assert st["first_tts_chunk"] == pytest.approx(250)
    assert st["ttfab_server"] == pytest.approx(955)
    assert rows[0]["meta"]["n_tokens"] == 5
    assert json.dumps(rows[0])  # serialisable

    # the user talks over the answer after all its audio was sent (after its TurnEnded):
    # no second, empty row for the turn (the browser showed it instead of the real one)
    tr.observe(Interrupt(turn_id=1, t_ns=t0 + 2500 * MS))
    tr.observe(TurnEnded(turn_id=1, t_ns=t0 + 2501 * MS, cancelled=True, reason="barge_in"))
    assert len(load_rows(out)) == 1


def test_summarise_percentiles() -> None:
    rows = [{"stages_ms": {"ttfab_server": float(v), "asr": None}} for v in range(1, 101)]
    s = summarise(rows)
    assert s["ttfab_server"]["n"] == 100
    assert s["ttfab_server"]["p50"] == pytest.approx(50.5)
    assert s["ttfab_server"]["p95"] == pytest.approx(95.05)
    assert "asr" not in s  # stages with no values are skipped


def test_phase1_config_extends_default():
    from voice_agent.config import REPO_ROOT, load_config

    base = load_config()
    p1 = load_config(REPO_ROOT / "configs" / "phase1.yaml")
    assert p1.turn.detector == "smart_turn" and base.turn.detector == "none"
    assert p1.vad.min_level_dbfs == -45 and base.vad.min_level_dbfs is None
    # untouched keys are inherited
    assert p1.llm.model == base.llm.model and p1.vad.threshold == base.vad.threshold


def _resolved(path: str) -> dict:
    from voice_agent.config import REPO_ROOT, load_config

    tree = load_config(REPO_ROOT / "configs" / path).model_dump()
    tree["run"].pop("name")
    return tree


def test_recommended_configs_are_the_measured_ones():
    # phase3.yaml spells its settings out; configs/ablation/ adds them one at a time, and that
    # chain is what was measured (notes/phase3_results.md)
    p3, p4 = _resolved("phase3.yaml"), _resolved("phase4.yaml")
    assert p3 == _resolved("ablation/Q33_question_hint.yaml")
    # phase4.yaml = phase3.yaml + barge-in, nothing else
    assert p4["interrupt"]["barge_in"] and not p3["interrupt"]["barge_in"]
    assert p4 == _resolved("ablation/Q33b_bargein.yaml")  # its barge-in benchmark
    p4["interrupt"] = p3["interrupt"]
    assert p4 == p3
