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
    # What the application sees looks like one stream: one Connected, first;
    # one request id; contiguous sequence ids; turn indexes without gaps.
    types = [m["type"] for m in msgs]
    assert types.count("Connected") == 1 and types[0] == "Connected"
    assert {m["request_id"] for m in msgs if "request_id" in m} == {"req-0"}
    seqs = [m["sequence_id"] for m in msgs if "sequence_id" in m]
    assert seqs == list(range(len(seqs)))
    turns = _turns(s)
    idx = [m["turn_index"] for m in turns]
    assert idx == sorted(idx)
    assert sorted(set(idx)) == list(range(len(set(idx))))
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


def test_merge_keeps_word_times_in_order():
    from deepgram_sagemaker.handoff.listen_v2 import _merge

    prefix = [{"word": "lot", "start": 306.16, "end": 306.30}, {"word": "to", "start": 306.32, "end": 306.40}]
    msg = {"type": "TurnInfo", "audio_window_start": 300.0,
           "words": [{"word": "Matthew.", "start": 306.30, "end": 306.62}, {"word": "That's", "start": 306.94,
                                                                           "end": 307.1}]}
    _merge(msg, prefix, 306.40, 290.0)
    assert [w["word"] for w in msg["words"]] == ["lot", "to", "Matthew.", "That's"]
    starts = [w["start"] for w in msg["words"]]
    assert starts == sorted(starts) and msg["words"][2]["start"] == 306.40
    assert msg["audio_window_start"] == 290.0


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
        line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("handoff #1"))
        assert line.startswith("handoff #1: agreed") and "end of turn" in line
        assert float(line.split("agreement ")[1].split("s/")[0]) >= 15.0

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

    async def test_cut_inside_one_long_turn_continues_the_turn(self, caplog):
        caplog.set_level(logging.INFO, logger="deepgram_sagemaker")

        class LongTurns(FakeV2Engine):
            turn_gap = 5.0  # one turn for the whole session

        s = Session(100, make_script(100, seed=2), qs=QS, engine_cls=LongTurns, path="v2/listen")
        await s.run()
        assert s.ht.handoff_count >= 1
        assert any("inside a turn" in r.getMessage() for r in caplog.records)
        assert_turns_continuous(s)
        turns = _turns(s)
        assert {m["turn_index"] for m in turns} == {0}
        ends = [m for m in turns if m["event"] == "EndOfTurn"]
        assert len(ends) == 1
        assert [m["event"] for m in turns].count("StartOfTurn") == 1

    async def test_words_trailing_the_audio_window_still_agree(self, caplog):
        """The old stream reports a turn's words 2 s after its audio window
        has passed them; a word only the new stream has so far is not a
        disagreement."""
        caplog.set_level(logging.INFO, logger="deepgram_sagemaker")
        s = _session(85, seed=5, options=lambda i: EngineOptions(word_lag=2.0 if i == 0 else 0.0))
        await s.run()
        line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("handoff #1"))
        assert line.startswith("handoff #1: agreed")
        assert_turns_continuous(s)

    async def test_disagreeing_stream_is_cut_by_force_at_max_overlap(self, caplog):
        caplog.set_level(logging.INFO, logger="deepgram_sagemaker")
        s = _session(85, seed=4, options=lambda i: EngineOptions(garble=i == 1))
        await s.run()
        assert s.ht.handoff_count == 1
        line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("handoff #1"))
        # Opened at 35 s; forced 40 s later, never earlier.
        assert line.startswith("handoff #1: forced after 4")
        turns = _turns(s)
        idx = [m["turn_index"] for m in turns]
        assert sorted(set(idx)) == list(range(len(set(idx))))
        seqs = [m["sequence_id"] for m in s.messages() if "sequence_id" in m]
        assert seqs == list(range(len(seqs)))
        assert {m["request_id"] for m in s.messages() if "request_id" in m} == {"req-0"}

    async def test_mismatch_restarts_the_agreement_clock(self, caplog):
        caplog.set_level(logging.INFO, logger="deepgram_sagemaker")
        script = make_script(85, seed=6)
        s = Session(85, script, qs=QS, engine_cls=FakeV2Engine, path="v2/listen",
                    options=lambda i: EngineOptions(garble_between=(36.0, 44.0) if i == 1 else None))
        await s.run()
        line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("handoff #1"))
        assert line.startswith("handoff #1: agreed")
        anchor = float(line.split("anchor=")[1].split("s ")[0])
        last_bad = max(w.end for w in script if 36.0 <= w.start < 44.0)
        assert anchor >= last_bad + 15.0
