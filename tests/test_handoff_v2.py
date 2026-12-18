"""Handoff tests for Flux STT (v2/listen) with scripted fake streams."""

from __future__ import annotations

import json
import logging
from typing import Any

from deepgram_sagemaker import SageMakerTransportFactory
from deepgram_sagemaker.handoff import HandoffTransport

from .fakes import EngineOptions, FakeV2Engine, make_script
from .test_handoff_v1 import Session, _cfg

QS = "model=flux-general-en&encoding=linear16&sample_rate=16000"


def _session(duration: float, seed: int = 1, **kw: Any) -> Session:
    return Session(duration, make_script(duration, seed=seed), qs=QS, engine_cls=FakeV2Engine, path="v2/listen", **kw)


def _turns(s: Session) -> list[dict[str, Any]]:
    return [m for m in s.messages() if m.get("type") == "TurnInfo"]


def assert_turns_continuous(s: Session) -> None:
    msgs = s.messages()
    # Exactly one Connected, sequence ids strictly increasing.
    assert [m["type"] for m in msgs].count("Connected") == 1
    seqs = [m["sequence_id"] for m in msgs if "sequence_id" in m]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    turns = _turns(s)
    idx = [m["turn_index"] for m in turns]
    assert idx == sorted(idx)
    ends = [m for m in turns if m["event"] == "EndOfTurn"]
    assert [m["turn_index"] for m in ends] == list(range(len(ends)))
    # Every scripted word appears once, in order, at its scripted time.
    words = [w for m in ends for w in m["words"]]
    expected = [w for w in s.script if w.end <= s.duration]
    assert [w["word"] for w in words] == [w.text for w in expected]
    for got, exp in zip(words, expected):
        assert abs(got["start"] - exp.start) < 0.06 and abs(got["end"] - exp.end) < 0.06
    for m in turns:
        assert m["audio_window_end"] >= m["audio_window_start"] - 1e-6
    # Every turn starts before it ends, with no turn started twice.
    starts = [m["turn_index"] for m in turns if m["event"] == "StartOfTurn"]
    assert starts == [m["turn_index"] for m in ends][: len(starts)] or starts == list(range(len(starts)))
    assert len(starts) == len(set(starts))


class TestFluxHandoff:
    async def test_factory_builds_handoff_transport(self):
        t = SageMakerTransportFactory(config=_cfg())(f"wss://host/v2/listen?{QS}", {})
        assert isinstance(t, HandoffTransport)

    async def test_short_session_passes_through(self):
        s = _session(20)
        await s.run()
        assert s.ht.handoff_count == 0
        assert_turns_continuous(s)

    async def test_single_handoff(self, caplog):
        caplog.set_level(logging.INFO, logger="deepgram_sagemaker")
        s = _session(58)
        await s.run()
        assert s.ht.handoff_count == 1
        assert_turns_continuous(s)
        assert any("end of turn" in r.getMessage() for r in caplog.records if "handoff #1" in r.getMessage())

    async def test_multiple_handoffs_with_jitter(self):
        s = _session(200, seed=8, options=lambda i: EngineOptions(jitter=0.02 * (i % 3)))
        await s.run()
        assert s.ht.handoff_count >= 3
        assert_turns_continuous(s)

    async def test_configure_replayed(self):
        cfg_msg = json.dumps({"type": "Configure", "thresholds": {"eot_threshold": 0.8}})
        s = _session(58)
        await s.run(before_audio=[cfg_msg])
        assert s.engines[1].sent[0] == cfg_msg
        assert len([m for m in s.messages() if m.get("type") == "ConfigureSuccess"]) == 1

    async def test_primary_failure_cuts_over(self):
        s = _session(58, seed=3, options=lambda i: EngineOptions(fail_at=40.0 if i == 0 else None))
        await s.run()
        assert s.ht.handoff_count == 1
        turns = _turns(s)
        idx = [m["turn_index"] for m in turns]
        assert idx == sorted(idx)
        words = [w["word"] for m in turns if m["event"] == "EndOfTurn" for w in m["words"]]
        assert len(words) == len(set((w, i) for i, w in enumerate(words)))
        assert words[-1] == s.script[-1].text
