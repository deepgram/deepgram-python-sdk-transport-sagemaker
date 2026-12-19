"""Handoff tests for Flux STT (v2/listen) with scripted fake streams."""

from __future__ import annotations

import json
import logging
from typing import Any, Callable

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


def test_merge_drops_the_old_streams_last_word_placed_later():
    """The new stream has A's last word only after the cut: the same word."""
    from deepgram_sagemaker.handoff.listen_v2 import _merge

    prefix = [{"word": "you", "start": 171.20, "end": 171.36}, {"word": "there?", "start": 172.24, "end": 172.32}]
    msg = {"type": "TurnInfo", "audio_window_start": 160.0,
           "words": [{"word": "you", "start": 171.28, "end": 171.36},
                     {"word": "there?", "start": 172.38, "end": 172.46},
                     {"word": "If", "start": 172.46, "end": 172.54}]}
    _merge(msg, prefix, 172.32, 160.0)
    assert [w["word"] for w in msg["words"]] == ["you", "there?", "If"]


def test_merge_keeps_a_real_repeat_at_the_seam():
    """"no no" across the cut: the new stream has both, so the second stays."""
    from deepgram_sagemaker.handoff.listen_v2 import _merge

    prefix = [{"word": "said", "start": 9.60, "end": 9.90}, {"word": "no", "start": 10.00, "end": 10.24}]
    msg = {"type": "TurnInfo", "audio_window_start": 9.0,
           "words": [{"word": "said", "start": 9.62, "end": 9.90}, {"word": "no", "start": 10.02, "end": 10.22},
                     {"word": "no", "start": 10.40, "end": 10.64}, {"word": "way", "start": 10.70, "end": 10.90}]}
    _merge(msg, prefix, 10.24, 9.0)
    assert [w["word"] for w in msg["words"]] == ["said", "no", "no", "way"]


def test_merge_does_not_repeat_a_run_the_new_stream_placed_later():
    """"no no" ends A's prefix; the new stream has the first "no" up to the
    cut and the second just after it: still two, not three."""
    from deepgram_sagemaker.handoff.listen_v2 import _merge

    prefix = [{"word": "said", "start": 9.60, "end": 9.90}, {"word": "no", "start": 10.00, "end": 10.20},
              {"word": "no", "start": 10.30, "end": 10.50}]
    msg = {"type": "TurnInfo", "audio_window_start": 9.0,
           "words": [{"word": "said", "start": 9.62, "end": 9.90}, {"word": "no", "start": 10.02, "end": 10.22},
                     {"word": "no", "start": 10.46, "end": 10.66}, {"word": "then", "start": 10.80, "end": 11.0}]}
    _merge(msg, prefix, 10.50, 9.0)
    assert [w["word"] for w in msg["words"]] == ["said", "no", "no", "then"]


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

    async def test_primary_error_without_candidate_is_recovered(self, caplog):
        """The primary fails before a next stream is open (Flux counts
        Connected as a payload, so the inner stream could not reconnect): a
        replacement takes over and the turns stay one stream's."""
        caplog.set_level(logging.INFO, logger="deepgram_sagemaker")
        for fail_at in (12.0, 17.3, 21.9, 26.4):
            s = _session(45, seed=3, options=lambda i, f=fail_at: EngineOptions(fail_at=f if i == 0 else None))
            await s.run()
            assert s.ht._primary is not None and s.ht._primary.info.index >= 1, fail_at
            assert_turns_continuous(s)
        assert any("opening a replacement stream" in r.getMessage() for r in caplog.records)

    async def test_recovery_inside_one_long_turn_continues_the_turn(self):
        class LongTurns(FakeV2Engine):
            turn_gap = 5.0  # one turn for the whole session

        s = Session(45, make_script(45, seed=2), qs=QS, engine_cls=LongTurns, path="v2/listen",
                    options=lambda i: EngineOptions(fail_at=20.0 if i == 0 else None))
        await s.run()
        assert s.ht._primary is not None and s.ht._primary.info.index >= 1
        assert_turns_continuous(s)
        assert {m["turn_index"] for m in _turns(s)} == {0}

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


class _Host:
    """Minimal host for driving the Flux strategy directly."""

    def __init__(self, agreement: float) -> None:
        self.out: list[dict[str, Any]] = []
        self.cuts: list[Any] = []
        self.t = 0.0
        self.agreement = agreement

    def emit(self, m: str) -> None:
        self.out.append(json.loads(m))

    def cutover(self, info: Any) -> None:
        self.cuts.append(info)

    def now(self) -> float:
        return self.t

    def send_control(self, *_a: Any) -> None:
        pass


def _new_stream_ahead(agreement: float) -> tuple[_Host, Any, Any, Any, Callable[..., None]]:
    """A finished turn 50; during the overlap B (offset 90 s) finishes the
    same next turn and a further short turn before A has finished it."""
    from deepgram_sagemaker.handoff.listen_v2 import ListenV2Strategy
    from deepgram_sagemaker.handoff.strategy import Role, StreamInfo

    host = _Host(agreement)
    st = ListenV2Strategy(host, {})
    old = StreamInfo(0, 0.0, Role.PRIMARY)
    new = StreamInfo(1, 90.0, Role.CANDIDATE, live_from=95.0)
    seq = {0: 0, 1: 0}

    def ti(stream: Any, event: str, idx: int, words: list[tuple[str, float, float]], ws: float, we: float) -> None:
        off = stream.offset
        seq[stream.index] += 1
        st.on_message(stream, json.dumps({
            "type": "TurnInfo", "request_id": f"req-{stream.index}", "event": event, "turn_index": idx,
            "sequence_id": seq[stream.index], "audio_window_start": ws - off, "audio_window_end": we - off,
            "words": [{"word": w, "start": s - off, "end": e - off} for w, s, e in words], "transcript": ""}))

    ti(old, "StartOfTurn", 50, [("x", 96.0, 96.3)], 96.0, 96.5)
    ti(old, "EndOfTurn", 50, [("x", 96.0, 96.3)], 96.0, 97.0)
    st.begin(old, new)
    tw = [("hello", 100.0, 100.3), ("there", 100.35, 100.5)]
    ti(old, "StartOfTurn", 51, tw, 100.0, 100.6)
    ti(new, "StartOfTurn", 3, tw, 100.0, 100.6)
    ti(new, "EndOfTurn", 3, tw, 100.0, 101.0)
    ti(new, "StartOfTurn", 4, [("yes", 101.2, 101.4)], 101.2, 101.5)
    ti(new, "EndOfTurn", 4, [("yes", 101.2, 101.4)], 101.2, 101.9)
    ti(old, "EndOfTurn", 51, tw, 100.0, 101.0)
    return host, st, old, new, ti


def _ends(host: _Host) -> list[tuple[int, list[str]]]:
    return [(m["turn_index"], [w["word"] for w in m["words"]]) for m in host.out if m.get("event") == "EndOfTurn"]


def test_turn_the_new_stream_finished_after_the_anchor_is_kept():
    host, _st, _old, _new, _ti = _new_stream_ahead(agreement=0.0)
    assert len(host.cuts) == 1 and host.cuts[0].anchor == 100.5
    assert _ends(host) == [(50, ["x"]), (51, ["hello", "there"]), (52, ["yes"])]


def test_emergency_cut_keeps_turns_the_new_stream_finished_later():
    host, st, _old, _new, _ti = _new_stream_ahead(agreement=1000.0)  # never agreed: no cut yet
    assert not host.cuts
    st.emergency()  # the old stream fails
    assert len(host.cuts) == 1
    assert _ends(host) == [(50, ["x"]), (51, ["hello", "there"]), (52, ["yes"])]


def test_acks_and_errors_are_not_held_while_a_cut_is_checked():
    from deepgram_sagemaker.handoff.listen_v1 import ListenV1Strategy
    from deepgram_sagemaker.handoff.listen_v2 import ListenV2Strategy
    from deepgram_sagemaker.handoff.strategy import Role, StreamInfo

    for cls, transcript in ((ListenV1Strategy, {"type": "Results", "is_final": True, "start": 50.0, "duration": 1.0,
                                                "channel": {"alternatives": [{"transcript": "", "words": []}]}}),
                            (ListenV2Strategy, {"type": "TurnInfo", "event": "Update", "turn_index": 3,
                                                "audio_window_start": 50.0, "audio_window_end": 51.0,
                                                "words": []})):
        host = _Host(1000.0)
        st = cls(host, {})
        old = StreamInfo(0, 0.0, Role.PRIMARY)
        new = StreamInfo(1, 40.0, Role.CANDIDATE, live_from=45.0)
        st.begin(old, new)
        st.pending = 49.0  # a cut point is being checked
        st.pending_since = 0.0
        st._evaluate = lambda: None  # type: ignore[method-assign]  # keep the check open
        for msg in ({"type": "ConfigureSuccess"}, {"type": "Error", "description": "x"}):
            st.on_message(old, json.dumps(msg))
        st.on_message(old, json.dumps(transcript))
        assert [m["type"] for m in host.out] == ["ConfigureSuccess", "Error"], cls.__name__
        assert [m["type"] for m in st.held] == [transcript["type"]]
