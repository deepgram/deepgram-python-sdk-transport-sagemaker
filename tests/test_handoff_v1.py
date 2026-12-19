"""Handoff tests for live speech-to-text (v1/listen) with scripted fake streams."""

from __future__ import annotations

import ast
import asyncio
import json
import logging
import struct
from typing import Any, Callable

import pytest

from deepgram_sagemaker import SageMakerConfig, SageMakerTransport, SageMakerTransportFactory
from deepgram_sagemaker.handoff import HandoffTransport

from .fakes import BPS, SW, EngineOptions, FakeClock, FakeV1Engine, make_script, make_tape

CHUNK = 0.1
QS = "model=nova-3&encoding=linear16&sample_rate=16000&interim_results=true"


def _cfg(**kw: Any) -> SageMakerConfig:
    # The next stream opens at age 90 - 40 - 15 = 35 s; agreement needs 15 s.
    base: dict[str, Any] = dict(endpoint_name="ep", region="us-east-2", max_stream_duration=90.0,
                                handoff_agreement=15.0, handoff_max_overlap=40.0)
    base.update(kw)
    return SageMakerConfig(**base)


async def _settle(n: int = 20) -> None:
    for _ in range(n):
        await asyncio.sleep(0)


class Session:
    def __init__(self, duration: float, script: list[SW], qs: str = QS, cfg: SageMakerConfig | None = None,
                 options: Callable[[int], EngineOptions] | None = None, header: bytes = b"",
                 engine_cls: type[FakeV1Engine] = FakeV1Engine, path: str = "v1/listen") -> None:
        self.duration = duration
        self.script = script
        self.tape = make_tape(duration)
        self.clock = FakeClock()
        self.engines: list[FakeV1Engine] = []
        self.options = options or (lambda i: EngineOptions())
        self.header = header
        self.qs_seen: list[str] = []

        def factory(q: str) -> FakeV1Engine:
            i = len(self.engines)
            self.qs_seen.append(q)
            opts = self.options(i)
            if i == 0 and header:
                opts.header_bytes = len(header)
            e = engine_cls(self.tape, script, q, opts, request_id=f"req-{i}")
            self.engines.append(e)
            return e

        self.ht = HandoffTransport(cfg or _cfg(), path, qs, inner_factory=factory, clock=self.clock,
                                   tick_interval=3600)
        self.out: list[Any] = []

    async def run(self, before_audio: list[str] | None = None, close: bool = True,
                  on_chunk: Callable[[int], Any] | None = None) -> list[Any]:
        async def reader() -> None:
            async for m in self.ht:
                self.out.append(m)

        rt = asyncio.create_task(reader())
        for m in before_audio or []:
            await self.ht.send(m)
        if self.header:
            await self.ht.send(self.header)
        n = int(self.duration / CHUNK)
        step = int(CHUNK * BPS)
        for i in range(n):
            self.clock.t += CHUNK
            await self.ht.send(self.tape[i * step:(i + 1) * step])
            self.ht._tick()
            await _settle()
            if on_chunk is not None:
                r = on_chunk(i)
                if asyncio.iscoroutine(r):
                    await r
        if close:
            await self.ht.send(json.dumps({"type": "CloseStream"}))
            await asyncio.wait_for(rt, timeout=5)
        await self.ht.close()
        return self.out

    # helpers --------------------------------------------------------------
    def messages(self) -> list[dict[str, Any]]:
        return [json.loads(m) for m in self.out if isinstance(m, str)]

    def finals(self) -> list[dict[str, Any]]:
        return [m for m in self.messages() if m.get("type") == "Results" and m.get("is_final")]

    def words(self) -> list[dict[str, Any]]:
        return [w for m in self.finals() for w in m["channel"]["alternatives"][0]["words"]]


def assert_continuous(s: Session, perm0: dict[int, int] | None = None, check_speakers: bool = False) -> None:
    words = s.words()
    expected = [w for w in s.script if w.end <= s.duration]
    assert [w["word"] for w in words] == [w.text for w in expected]
    for got, exp in zip(words, expected):
        assert got["start"] == pytest.approx(exp.start, abs=0.06)
        assert got["end"] == pytest.approx(exp.end, abs=0.06)
        if check_speakers:
            assert got["speaker"] == (perm0 or {}).get(exp.speaker, exp.speaker)
    for a, b in zip(words, words[1:]):
        assert b["start"] >= a["start"]
    finals = s.finals()
    for a, b in zip(finals, finals[1:]):
        assert b["start"] >= a["start"] + a["duration"] - 1e-6
    assert_single_stream_shape(s)


def assert_single_stream_shape(s: Session) -> None:
    """What an application sees must look like one stream."""
    msgs = s.messages()
    types = [m["type"] for m in msgs]
    assert set(types) <= {"Results", "Metadata", "ConfigureSuccess", "UtteranceEnd", "SpeechStarted"}
    if "Metadata" in types:
        assert types.count("Metadata") == 1 and types[-1] == "Metadata"
        assert msgs[-1]["request_id"] == "req-0"
    for m in msgs:
        if m["type"] == "Results":
            assert m["metadata"]["request_id"] == "req-0"
        elif "request_id" in m:
            assert m["request_id"] == "req-0"
    final_end = 0.0
    last_word_end = 0.0
    for m in msgs:
        if m["type"] != "Results":
            continue
        words = m["channel"]["alternatives"][0]["words"]
        # Interim and final results never reach back before what is final.
        assert m["start"] >= final_end - 1e-6
        for w in words:
            assert (w["start"] + w["end"]) / 2 >= last_word_end - 1e-6
        if m["is_final"]:
            final_end = m["start"] + m["duration"]
            if words:
                last_word_end = words[-1]["end"]


class TestNoHandoff:
    async def test_short_session_is_passed_through_unchanged(self):
        script = make_script(20)
        s = Session(20, script)
        await s.run()
        # Same audio straight into one engine.
        direct = FakeV1Engine(s.tape, script, QS, request_id="req-0")
        step = int(CHUNK * BPS)
        for i in range(int(20 / CHUNK)):
            await direct.send(s.tape[i * step:(i + 1) * step])
        await direct.send(json.dumps({"type": "CloseStream"}))
        expected = []
        while True:
            m = await direct.recv()
            if m is None:
                break
            expected.append(m)
        assert s.out == expected
        assert s.ht.handoff_count == 0
        assert len(s.engines) == 1

    async def test_disabled_config_builds_plain_transport(self):
        factory = SageMakerTransportFactory(config=_cfg(stream_handoff=False))
        t = factory(f"wss://host/v1/listen?{QS}", {})
        assert type(t) is SageMakerTransport

    async def test_factory_builds_handoff_transport_for_listen(self):
        factory = SageMakerTransportFactory(config=_cfg())
        t = factory(f"wss://host/v1/listen?{QS}", {})
        assert isinstance(t, HandoffTransport)
        assert isinstance(t, SageMakerTransport)
        assert t.invocation_path == "v1/listen"

    @pytest.mark.parametrize("url", [
        "wss://host/v1/listen?model=nova-3&encoding=speex&sample_rate=16000",
        "wss://host/v1/listen?model=nova-3&encoding=linear16&sample_rate=16000&channels=2&multichannel=true",
        "wss://host/v1/speak?model=aura-2",
    ])
    async def test_factory_uses_plain_transport_when_unsupported(self, url):
        factory = SageMakerTransportFactory(config=_cfg())
        assert type(factory(url, {})) is SageMakerTransport


class TestSingleHandoff:
    async def test_transcript_is_continuous(self, caplog):
        caplog.set_level(logging.INFO, logger="deepgram_sagemaker")
        script = make_script(70)
        s = Session(70, script)
        await s.run()
        assert s.ht.handoff_count == 1
        assert_continuous(s)
        assert any(r.getMessage().startswith("handoff #1") for r in caplog.records)
        # Old stream got CloseStream after its last audio and was closed.
        assert s.engines[0].sent[-1] == json.dumps({"type": "CloseStream"})
        assert s.engines[0].closed

    async def test_new_stream_gets_preroll_and_offset(self):
        script = make_script(70)
        s = Session(70, script, cfg=_cfg(handoff_preroll=4.0))
        await s.run()
        b = s.engines[1]
        assert b.offset is not None
        # Opened at age 35 s: about 35 s of audio sent, minus 4 s pre-roll.
        assert b.offset == pytest.approx(31.0, abs=0.25)

    async def test_session_metadata_is_aggregated(self):
        s = Session(70, make_script(70))
        await s.run()
        meta = [m for m in s.messages() if m.get("type") == "Metadata"]
        assert len(meta) == 1
        assert meta[0]["duration"] == pytest.approx(70.0, abs=0.01)
        assert meta[0]["request_id"] == "req-0"
        assert meta[0]["handoff"] == {"count": 1, "request_ids": ["req-0", "req-1"]}

    async def test_timing_jitter_between_streams_does_not_duplicate(self):
        script = make_script(70, seed=3)
        s = Session(70, script, options=lambda i: EngineOptions(jitter=0.04 * i, final_every=1.7 + 0.4 * i))
        await s.run()
        assert s.ht.handoff_count == 1
        assert_continuous(s)

    async def test_interims_never_move_backwards_after_cutover(self):
        s = Session(70, make_script(70))
        await s.run()
        assert s.ht.handoff_count == 1
        # Checks every Results message (interim and final) against the last final.
        assert_single_stream_shape(s)


class TestMultipleHandoffs:
    async def test_three_handoffs(self):
        script = make_script(200, seed=5)
        s = Session(200, script, options=lambda i: EngineOptions(jitter=0.01 * (i % 3)))
        await s.run()
        assert s.ht.handoff_count >= 3
        assert_continuous(s)
        assert all(e.closed for e in s.engines)
        meta = [m for m in s.messages() if m.get("type") == "Metadata"]
        assert meta[-1]["duration"] == pytest.approx(200.0, abs=0.01)
        assert meta[-1]["handoff"]["count"] == s.ht.handoff_count


class TestDiarization:
    async def test_speakers_are_remapped_across_handoffs(self, caplog):
        caplog.set_level(logging.INFO, logger="deepgram_sagemaker")
        script = make_script(200, seed=11, speakers=3)
        perms = [{}, {0: 1, 1: 2, 2: 0}, {0: 2, 1: 0, 2: 1}, {0: 1, 1: 0, 2: 2}]
        s = Session(200, script, qs=QS + "&diarize=true", options=lambda i: EngineOptions(speaker_perm=perms[i % 4]))
        await s.run()
        assert s.ht.handoff_count >= 3
        assert_continuous(s, check_speakers=True)
        lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("handoff #")]
        mapping = ast.literal_eval(lines[0].split("speaker_map=")[1].split(";")[0])
        assert mapping == {1: 0, 2: 1, 0: 2}  # inverse of the new stream's permutation

    async def test_new_speaker_after_handoff_gets_fresh_id(self):
        # Speaker 2 only appears after the first handoff; the new stream calls
        # it 0, which is already taken by a known speaker.
        script = make_script(70, seed=4, speakers=2, new_speaker_at=40.0)
        assert any(w.speaker == 2 for w in script)
        perms = [{}, {0: 1, 1: 2, 2: 0}]
        s = Session(70, script, qs=QS + "&diarize=true", options=lambda i: EngineOptions(speaker_perm=perms[i]))
        await s.run()
        assert s.ht.handoff_count == 1
        words = s.words()
        new_ids = {w["speaker"] for w, sw in zip(words, script) if sw.speaker == 2}
        assert new_ids == {2}
        assert_continuous(s, check_speakers=True)


class TestFallbacks:
    async def test_unmatched_text_falls_back_to_time_cut(self, caplog):
        caplog.set_level(logging.INFO, logger="deepgram_sagemaker")
        script = make_script(85, seed=2)
        s = Session(85, script, options=lambda i: EngineOptions(garble=i == 1))
        await s.run()
        assert s.ht.handoff_count == 1
        line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("handoff #1"))
        assert "time cut" in line
        words = s.words()
        texts = [w["word"].rstrip("x") for w in words]
        assert texts == [w.text for w in script]
        for a, b in zip(words, words[1:]):
            assert b["start"] >= a["end"] - 1e-6

    async def test_primary_failure_cuts_over_immediately(self):
        script = make_script(70, seed=6)
        s = Session(70, script, options=lambda i: EngineOptions(fail_at=40.0 if i == 0 else None))
        await s.run()
        assert s.ht.handoff_count == 1
        words = s.words()
        # Words after the failure all come from the new stream, with no repeats.
        assert [w["word"] for w in words] == [w.text for w in script][: len(words)]
        assert words[-1]["word"] == script[-1].text
        assert len(words) == len(script)

    async def test_primary_end_without_candidate_ends_session(self):
        s = Session(20, make_script(20), options=lambda i: EngineOptions(end_at=10.0))
        await s.run(close=False)
        assert s.out and s.ht._eof

    async def test_primary_error_without_candidate_is_recovered(self, caplog):
        """The primary fails before a next stream is open: a replacement
        opens from the ring buffer and the application sees one stream."""
        caplog.set_level(logging.INFO, logger="deepgram_sagemaker")
        script = make_script(50, seed=4)
        s = Session(50, script, options=lambda i: EngineOptions(fail_at=20.0 if i == 0 else None))
        await s.run()
        assert any("opening a replacement stream" in r.getMessage() for r in caplog.records)
        assert len(s.engines) >= 2 and s.ht._primary is not None and s.ht._primary.info.index >= 1
        assert_continuous(s)

    async def test_recovery_retries_a_replacement_that_fails_to_open(self):
        script = make_script(50, seed=5)
        s = Session(50, script, options=lambda i: EngineOptions(
            fail_at=20.0 if i == 0 else None,
            connect_error=ConnectionError("throttled") if i in (1, 2) else None))

        async def wait_for_recovery(i: int) -> None:
            while s.ht._failed is not None:  # backoff runs on the real clock
                await asyncio.sleep(0.05)

        await s.run(on_chunk=wait_for_recovery)
        assert len(s.engines) >= 4
        assert s.engines[3].connected
        assert_continuous(s)

    async def test_recovery_keeps_configure_and_drops_keepalive(self):
        """Messages the application sends while the replacement opens: a
        Configure is replayed to it, a KeepAlive has nowhere to go."""
        script = make_script(40, seed=8)
        s = Session(40, script, options=lambda i: EngineOptions(fail_at=20.0 if i == 0 else None))
        configure = json.dumps({"type": "Configure", "processors": {"x": 1}})

        during: list[int] = []

        def hook(i: int) -> Any:
            if s.ht._failed is not None:
                during.append(i)

                async def send() -> None:
                    await s.ht.send(configure)
                    await s.ht.send(json.dumps({"type": "KeepAlive"}))
                return send()
            return None

        real_open = s.ht._open_candidate

        async def slow_open(*a: Any, **kw: Any) -> bool:
            await asyncio.sleep(0)
            for _ in range(5):
                await _settle()
            return await real_open(*a, **kw)

        s.ht._open_candidate = slow_open  # type: ignore[method-assign]
        await s.run(on_chunk=hook)
        assert during
        assert configure in s.ht._configure_history
        assert any(m == configure for m in s.engines[1].sent)
        assert not any(isinstance(m, str) and "KeepAlive" in m for e in s.engines for m in e.sent)
        assert_continuous(s)

    async def test_close_during_recovery_ends_the_session(self):
        s = Session(30, make_script(30), options=lambda i: EngineOptions(
            fail_at=10.0 if i == 0 else None, connect_error=ConnectionError("down") if i > 0 else None))
        out: list[Any] = []
        step = int(CHUNK * BPS)
        for i in range(int(12 / CHUNK)):
            s.clock.t += CHUNK
            await s.ht.send(s.tape[i * step:(i + 1) * step])
            await _settle()
        assert s.ht._failed is not None
        await s.ht.send(json.dumps({"type": "CloseStream"}))  # must not raise
        while (m := await asyncio.wait_for(s.ht.recv(), 5)) is not None:
            out.append(m)
        assert out
        await s.ht.close()

    async def test_failed_write_with_a_next_stream_open_cuts_over(self):
        """A send nobody waits for fails on the primary while a next stream
        is open: the session cuts over instead of ending."""
        script = make_script(70, seed=6)
        s = Session(70, script)
        sentinel = b"\x01" * 7
        state = {"done": False}

        def hook(i: int) -> None:
            ht = s.ht
            if state["done"] or ht._candidate is None or ht._primary is None or ht._primary.info.index != 0:
                return
            state["done"] = True
            engine = s.engines[0]
            real = engine.send

            async def send(data: Any) -> None:
                if data == sentinel:
                    raise ConnectionError("broken pipe")
                await real(data)

            engine.send = send  # type: ignore[method-assign]
            ht._primary.enqueue(sentinel)  # no future

        await s.run(on_chunk=hook)
        assert state["done"]
        assert s.ht.handoff_count >= 1
        assert s.ht._primary is not None and s.ht._primary.info.index >= 1
        words = s.words()
        assert [w["word"] for w in words] == [w.text for w in script]

    async def test_terminal_error_is_not_retried_with_a_replacement(self):
        class Rejected(Exception):
            status_code = 400

        s = Session(30, make_script(30))
        out: list[Any] = []

        async def reader() -> None:
            try:
                async for m in s.ht:
                    out.append(m)
            except Rejected as exc:
                out.append(exc)

        rt = asyncio.create_task(reader())
        step = int(CHUNK * BPS)
        for i in range(100):
            s.clock.t += CHUNK
            await s.ht.send(s.tape[i * step:(i + 1) * step])
            await _settle()
        s.engines[0].q.put_nowait(Rejected("400 bad request"))
        await asyncio.wait_for(rt, 2)
        assert isinstance(out[-1], Rejected)
        assert len(s.engines) == 1
        await s.ht.close()

    async def test_replacement_refused_terminally_is_not_retried(self):
        class Rejected(Exception):
            status_code = 400

        s = Session(30, make_script(30), options=lambda i: EngineOptions(
            fail_at=10.0 if i == 0 else None, connect_error=Rejected("400") if i > 0 else None))
        with pytest.raises(ConnectionError):
            await s.run()
        assert len(s.engines) == 2  # one attempt, then the original error

    async def test_replacement_covers_a_last_final_older_than_the_preroll(self):
        """Long speech without endpoints: the last final is 14 s old when
        the primary fails; the ring still has the audio from there."""
        script = make_script(70)
        s = Session(70, script, cfg=_cfg(max_stream_duration=300.0, handoff_max_overlap=100.0),
                    options=lambda i: EngineOptions(final_every=15.0 if i == 0 else 2.0,
                                                    fail_at=44.0 if i == 0 else None))
        await s.run()
        assert_continuous(s)

    async def test_failure_while_the_next_stream_connects_opens_one_replacement(self):
        class SlowConnect(FakeV1Engine):
            async def connect(self) -> None:
                if self.request_id in ("req-1", "req-2"):
                    await asyncio.sleep(0.3 if self.request_id == "req-1" else 0.6)
                await super().connect()

        script = make_script(70)
        s = Session(70, script, engine_cls=SlowConnect,
                    options=lambda i: EngineOptions(fail_at=35.3 if i == 0 else None))

        async def slow(i: int) -> None:
            if 350 <= i <= 380:
                await asyncio.sleep(0.05)  # real time for the connects

        await s.run(on_chunk=slow)
        assert all(e.closed for e in s.engines)
        indexes = [st.info.index for st in s.ht._streams]
        assert len(indexes) == len(set(indexes))
        assert_continuous(s)

    async def test_a_slow_scheduled_next_stream_does_not_use_up_the_retry_budget(self):
        """The scheduled next stream is stuck connecting when the primary
        fails: it is cancelled, and the replacement gets the whole budget."""
        class SlowConnect(FakeV1Engine):
            async def connect(self) -> None:
                if self.request_id == "req-1":
                    await asyncio.sleep(1.5)
                if self.request_id == "req-2":
                    await asyncio.sleep(0.6)
                await super().connect()

        script = make_script(70)
        s = Session(70, script, engine_cls=SlowConnect, cfg=_cfg(retry_budget=1.0),
                    options=lambda i: EngineOptions(fail_at=35.3 if i == 0 else None))

        async def slow(i: int) -> None:
            if 350 <= i <= 400:
                await asyncio.sleep(0.05)

        await s.run(on_chunk=slow)
        assert all(e.closed for e in s.engines)
        assert not s.engines[1].connected
        assert_continuous(s)

    async def test_finalize_and_end_of_audio_during_recovery_reach_the_replacement(self):
        script = make_script(40, seed=8)
        s = Session(40, script, options=lambda i: EngineOptions(fail_at=20.0 if i == 0 else None))
        finalize = json.dumps({"type": "Finalize"})
        sent: list[int] = []

        def hook(i: int) -> Any:
            if s.ht._failed is not None and not sent:
                sent.append(i)
                return s.ht.send(finalize)
            return None

        real_open = s.ht._open_candidate

        async def slow_open(*a: Any, **kw: Any) -> bool:
            for _ in range(5):
                await _settle()
            return await real_open(*a, **kw)

        s.ht._open_candidate = slow_open  # type: ignore[method-assign]
        await s.run(on_chunk=hook)
        assert sent
        assert finalize in s.engines[1].sent

    async def test_primary_error_without_candidate_surfaces(self):
        """Every replacement fails too: the error reaches the application
        once the retry budget is spent."""
        s = Session(5, make_script(5), options=lambda i: EngineOptions(fail_at=2.0))
        out: list[Any] = []
        with pytest.raises(ConnectionError):
            async def drive() -> None:
                step = int(CHUNK * BPS)
                for i in range(int(5 / CHUNK)):
                    await s.ht.send(s.tape[i * step:(i + 1) * step])
                    await _settle()
            await drive()
            while True:
                m = await asyncio.wait_for(s.ht.recv(), 10)
                if m is None:
                    break
                out.append(m)
        assert len(s.engines) <= s.ht._config.max_retries + 2
        await s.ht.close()

    async def test_candidate_connect_failure_is_retried(self, caplog):
        caplog.set_level(logging.INFO, logger="deepgram_sagemaker")
        s = Session(70, make_script(70), options=lambda i: EngineOptions(
            connect_error=ConnectionError("throttled") if i == 1 else None))
        await s.run()
        assert s.ht.handoff_count == 1
        assert any("failed to open" in r.getMessage() for r in caplog.records)
        assert_continuous(s)

    async def test_results_stay_on_session_timeline_after_handoff_is_disabled(self):
        """Every stream after the first fails: the handoff turns off, but the
        stream that took over keeps its offset, request id and order."""
        script = make_script(200)
        s = Session(200, script, options=lambda i: EngineOptions(
            connect_error=ConnectionError("boom") if i >= 2 else None))
        await s.run()
        assert s.ht.handoff_count == 1 and s.ht._disabled_reason is not None
        assert_continuous(s)

    async def test_parser_failure_during_overlap_abandons_next_stream(self):
        script = make_script(70, seed=3)

        def break_parser(i: int) -> None:
            if i == 400 and s.ht._candidate is not None:  # 40 s, while the next stream is open
                def boom(_raw: bytes) -> None:
                    raise ValueError("bad audio")
                assert s.ht._parser is not None
                s.ht._parser.feed = boom  # type: ignore[method-assign]

        s = Session(70, script)
        await s.run(on_chunk=break_parser)
        assert s.ht._disabled_reason is not None and "parser" in s.ht._disabled_reason
        assert s.ht.handoff_count == 0 and s.ht._candidate is None
        assert_continuous(s)

    async def test_forced_cut_at_deadline(self, caplog):
        # The new stream never pauses after a matched word in strict mode and
        # its last words never match, so only the forced/relaxed rules cut.
        caplog.set_level(logging.INFO, logger="deepgram_sagemaker")
        script = make_script(85, seed=9)
        s = Session(85, script, options=lambda i: EngineOptions(garble=i == 1))
        await s.run()
        assert s.ht.handoff_count == 1
        line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("handoff #1"))
        assert line.startswith("handoff #1: forced after 4") and float(line.split("agreement ")[1].split("s/")[0]) < 1.0
        texts = [w["word"].rstrip("x") for w in s.words()]
        assert texts == [w.text for w in script]

    async def test_forced_cut_time_is_bounded_by_max_overlap(self):
        script = make_script(85, seed=9)
        cut_at: list[float] = []
        s = Session(85, script, options=lambda i: EngineOptions(garble=i == 1))
        s.ht_cutover = s.ht.cutover

        def spy(info: Any) -> None:
            cut_at.append(s.clock.t - 1000.0)
            s.ht_cutover(info)

        s.ht.cutover = spy  # type: ignore[method-assign]
        s.ht._strategy.host = s.ht  # the strategy calls host.cutover
        await s.run()
        # Opened at 35 s; forced at 35 + 40 = 75 s (plus one chunk of slack).
        assert len(cut_at) == 1 and 75.0 <= cut_at[0] <= 75.5


class TestControlMessages:
    async def test_close_during_overlap_keeps_old_stream(self):
        script = make_script(45)
        s = Session(45, script)  # candidate opens at 35 s, the session ends before agreement
        await s.run()
        assert s.ht.handoff_count == 0
        assert len(s.engines) == 2 and s.engines[1].closed
        assert_continuous(s)

    async def test_configure_is_replayed_and_its_ack_hidden(self):
        cfg_msg = json.dumps({"type": "Configure", "keyterms": ["deepgram"]})
        s = Session(70, make_script(70))
        await s.run(before_audio=[cfg_msg])
        b = s.engines[1]
        assert b.sent[0] == cfg_msg  # before any audio
        acks = [m for m in s.messages() if m.get("type") == "ConfigureSuccess"]
        assert len(acks) == 1

    async def test_keepalive_reaches_both_streams_during_overlap(self):
        ka = json.dumps({"type": "KeepAlive"})
        s = Session(45, make_script(45))

        async def send_ka(i: int) -> None:
            if i == 380:
                await s.ht.send(ka)

        await s.run(on_chunk=send_ka)
        assert ka in s.engines[0].sent and ka in s.engines[1].sent


class TestAudioFormats:
    async def test_wav_header_is_detected_and_new_stream_gets_raw_params(self):
        script = make_script(70)
        header = b"RIFF" + struct.pack("<I", 0xFFFFFFFF) + b"WAVE" + b"fmt " + struct.pack(
            "<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16) + b"data" + struct.pack("<I", 0xFFFFFFFF)
        s = Session(70, script, qs="model=nova-3", header=header)
        await s.run()
        assert s.ht.handoff_count == 1
        assert "encoding=linear16" in s.qs_seen[1] and "sample_rate=16000" in s.qs_seen[1]
        assert s.qs_seen[0] == "model=nova-3"
        assert_continuous(s)

    async def test_unknown_container_disables_handoff(self, caplog):
        caplog.set_level(logging.WARNING, logger="deepgram_sagemaker")
        s = Session(70, make_script(70), qs="model=nova-3", header=b"OggS" + b"\0" * 60)
        s.engines_header_skip = True
        await s.run()
        assert s.ht.handoff_count == 0
        assert len(s.engines) == 1
        assert any("stream handoff disabled" in r.getMessage() for r in caplog.records)


class TestAgreement:
    async def test_mismatch_restarts_the_agreement_clock(self, caplog):
        caplog.set_level(logging.INFO, logger="deepgram_sagemaker")
        script = make_script(85, seed=12)
        # Stream 1 disagrees on words between 36 s and 44 s of audio.
        s = Session(85, script, options=lambda i: EngineOptions(garble_between=(36.0, 44.0) if i == 1 else None))
        await s.run()
        assert s.ht.handoff_count >= 1
        line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("handoff #1"))
        assert line.startswith("handoff #1: agreed")
        anchor = float(line.split("anchor=")[1].split("s ")[0])
        last_bad = max(w.end for w in script if 36.0 <= w.start < 44.0)
        assert anchor >= last_bad + 15.0
        assert_continuous(s)

    async def test_agreement_is_reached_without_mismatch(self, caplog):
        caplog.set_level(logging.INFO, logger="deepgram_sagemaker")
        s = Session(70, make_script(70, seed=13))
        await s.run()
        line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("handoff #1"))
        assert line.startswith("handoff #1: agreed")
        agreed = float(line.split("agreement ")[1].split("s/")[0])
        assert agreed >= 15.0

    def test_word_on_the_edge_is_not_a_mismatch(self):
        """A word whose midpoint is just inside ``end`` on one stream and just
        outside on the other (live Flux: 45.62 vs 45.64) is still a match."""
        from deepgram_sagemaker.handoff.words import AgreementTracker, Word

        a = [Word("this", 45.44, 45.60), Word("is", 45.60, 45.68)]
        b = [Word("this", 45.42, 45.58), Word("is", 45.58, 45.66)]
        for old, new in ((a, b), (b, a)):
            t = AgreementTracker(40.0)
            assert t.update(old, new, 45.62) == pytest.approx(5.62)
            assert t.mismatches == 0
        t = AgreementTracker(40.0)
        t.update(a[:1], b, 45.62)  # "is" really missing from the old stream
        assert t.mismatches == 1

    async def test_inconsistent_speakers_prevent_agreement(self, caplog):
        caplog.set_level(logging.INFO, logger="deepgram_sagemaker")
        s = Session(85, make_script(85, seed=14), qs=QS + "&diarize=true",
                    options=lambda i: EngineOptions(speaker_noise=i == 1))
        await s.run()
        line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("handoff #1"))
        assert line.startswith("handoff #1: forced")


class TestTiming:
    def test_default_open_time(self):
        cfg = SageMakerConfig(endpoint_name="ep")
        assert cfg.max_stream_duration == 1500.0
        assert cfg.handoff_agreement == 30.0
        assert cfg.handoff_max_overlap == 120.0
        # A forced cut lands by max_stream_duration, well before 1800 s.
        assert cfg.handoff_open_at == 1500.0 - 120.0 - 15.0
        assert cfg.handoff_open_at + 15.0 + cfg.handoff_max_overlap <= cfg.max_stream_duration

    @pytest.mark.parametrize("kw, match", [
        (dict(max_stream_duration=1800.0), "below the SageMaker"),
        (dict(handoff_agreement=130.0), "must not exceed"),
        (dict(handoff_agreement=-1.0), "non-negative"),
        (dict(handoff_max_overlap=0.0), "handoff_max_overlap must be positive"),
        (dict(max_stream_duration=130.0), "shorter than max_stream_duration"),
        (dict(handoff_preroll=-1.0), "handoff_preroll"),
    ])
    def test_validation(self, kw, match):
        with pytest.raises(ValueError, match=match):
            SageMakerConfig(endpoint_name="ep", **kw)


def test_speaker_silent_in_overlap_takes_an_unused_known_id() -> None:
    from deepgram_sagemaker.handoff.words import SpeakerMap, SpeakerRegistry

    reg = SpeakerRegistry()
    first = SpeakerMap(reg, identity=True)
    assert [first(0), first(1), first(0)] == [0, 1, 0]
    # Only speaker 0 talked during the overlap: the new stream's local 1 is
    # the other known speaker, not a new one.
    second = SpeakerMap(reg, {0: 0})
    assert second(1) == 1
    # Every known id is used: a third local speaker is new.
    assert second(2) == 2
    # Among unused known ids, the most recently heard one is chosen.
    third = SpeakerMap(reg, {5: 2})
    second(0)
    second(1)
    assert third(7) == 1


class _Inner:
    """Inner stream with a controllable send."""

    def __init__(self, fail: bool = False) -> None:
        self.gate = asyncio.Event()
        self.q: asyncio.Queue[Any] = asyncio.Queue()
        self.fail = fail

    async def connect(self) -> None:
        pass

    async def send(self, data: Any) -> None:
        if self.fail:
            raise ConnectionError("broken pipe")
        await self.gate.wait()  # slow network / flow control

    async def recv(self) -> Any:
        return await self.q.get()

    async def close(self) -> None:
        self.q.put_nowait(None)


class TestSendNeverHangs:
    async def test_close_during_a_blocked_send_fails_the_send(self):
        ht = HandoffTransport(_cfg(), "v1/listen", "encoding=linear16&sample_rate=16000",
                              inner_factory=lambda qs: _Inner())
        t = asyncio.create_task(ht.send(b"\0" * 3200))
        await asyncio.sleep(0.01)
        await ht.close()
        with pytest.raises(RuntimeError, match="closed"):
            await asyncio.wait_for(t, 2)

    async def test_failed_send_without_a_waiter_does_not_stop_later_sends(self):
        """The stream fails before it returned anything (its own reconnects
        are used up): no replacement, and the error reaches the application."""
        ht = HandoffTransport(_cfg(), "v1/listen", "encoding=linear16&sample_rate=16000",
                              inner_factory=lambda qs: _Inner(fail=True))
        await ht.connect()
        assert ht._primary is not None
        ht._primary.enqueue(b"\0" * 320)  # nobody waits for this one
        await _settle()
        with pytest.raises(ConnectionError):
            await asyncio.wait_for(ht.send(b"\0" * 3200), 2)
        with pytest.raises(ConnectionError):
            await asyncio.wait_for(ht.recv(), 2)
        assert await asyncio.wait_for(ht.recv(), 2) is None  # the error is followed by end of stream
        await ht.close()


class TestCloseWhileConnecting:
    async def test_close_releases_a_next_stream_that_is_still_connecting(self):
        closed: list[int] = []

        class Slow(_Inner):
            def __init__(self, i: int) -> None:
                super().__init__()
                self.i = i

            async def connect(self) -> None:
                if self.i > 0:
                    await asyncio.sleep(10)

            async def close(self) -> None:
                closed.append(self.i)
                await super().close()

        made: list[Slow] = []

        def factory(qs: str) -> Slow:
            made.append(Slow(len(made)))
            return made[-1]

        clock = FakeClock()
        ht = HandoffTransport(_cfg(), "v1/listen", "encoding=linear16&sample_rate=16000", inner_factory=factory,
                              clock=clock, tick_interval=3600)
        await ht.connect()
        made[0].gate.set()
        step = int(CHUNK * BPS)
        for _ in range(int(36 / CHUNK)):
            clock.t += CHUNK
            await ht.send(b"\0" * step)
        ht._tick()
        await _settle()
        assert ht._connecting and len(made) == 2
        await ht.close()
        await _settle()
        assert sorted(closed) == [0, 1]


class TestParserSafety:
    async def test_audio_time_that_stops_advancing_turns_handoff_off(self):
        script = make_script(60)

        def freeze(i: int) -> None:
            if i == 100:  # 10 s: the parser stops advancing (lost its place)
                p = s.ht._parser
                assert p is not None
                orig = p.feed

                def stuck(raw: bytes) -> None:
                    t = p.seconds
                    orig(raw)
                    p.seconds = t
                p.feed = stuck  # type: ignore[method-assign]

        s = Session(60, script)
        await s.run(on_chunk=freeze)
        assert s.ht._disabled_reason is not None and "stopped" in s.ht._disabled_reason
        assert s.ht._ring is None and s.ht._candidate is None and s.ht.handoff_count == 0
        assert_continuous(s)

    async def test_buffered_audio_is_capped(self, monkeypatch):
        import deepgram_sagemaker.handoff.transport as ht_module

        monkeypatch.setattr(ht_module, "MAX_RING_BYTES", 64_000)  # 2 s of audio, below the pre-roll
        s = Session(20, make_script(20))
        await s.run()
        assert s.ht._disabled_reason is not None and "buffered" in s.ht._disabled_reason
        assert_continuous(s)


def test_shift_moves_search_hit_times():
    from deepgram_sagemaker.handoff.listen_v1 import _shift

    msg = {"type": "Results", "start": 1.0, "channel": {
        "alternatives": [{"words": [{"word": "a", "start": 1.0, "end": 1.2}]}],
        "search": [{"query": "a", "hits": [{"confidence": 0.9, "start": 1.0, "end": 1.2, "snippet": "a"}]}]}}
    _shift(msg, 100.0)
    hit = msg["channel"]["search"][0]["hits"][0]
    assert (hit["start"], hit["end"]) == (101.0, 101.2)
    assert msg["channel"]["alternatives"][0]["words"][0]["start"] == 101.0


class TestDisabledHandoff:
    def _ht(self, monkeypatch: Any, qs: str) -> HandoffTransport:
        import deepgram_sagemaker.transport as base_module

        monkeypatch.setattr(base_module.SageMakerTransport, "_setup_credentials", lambda self: None)
        return HandoffTransport(_cfg(), "v1/listen", qs)

    async def test_first_stream_reconnects_when_handoff_is_off_from_the_start(self, monkeypatch):
        ht = self._ht(monkeypatch, "encoding=speex&sample_rate=16000")
        assert ht._disabled_reason is not None
        ht._start()
        assert ht._primary is not None and ht._primary.transport._reconnect_mid_stream is True
        await ht.close()

    async def test_first_stream_reconnects_when_handoff_turns_off_later(self, monkeypatch):
        ht = self._ht(monkeypatch, "encoding=linear16&sample_rate=16000")
        ht._start()
        assert ht._primary is not None and ht._primary.transport._reconnect_mid_stream is False
        ht._disable("test")
        assert ht._primary.transport._reconnect_mid_stream is True
        await ht.close()

    async def test_a_stream_that_took_over_never_reconnects_itself(self, monkeypatch):
        ht = self._ht(monkeypatch, "encoding=linear16&sample_rate=16000")
        ht._start()
        assert ht._primary is not None
        ht._primary.info.index = 1  # as after a handoff
        ht.handoff_count = 1
        ht._disable("test")
        assert ht._primary.transport._reconnect_mid_stream is False
        await ht.close()


class TestHousekeeping:
    async def test_ticker_stops_when_the_session_ends(self):
        s = Session(20, make_script(20), options=lambda i: EngineOptions(end_at=10.0))
        await s.run(close=False)
        assert s.ht._eof and s.ht._ticker is not None
        await _settle()
        assert s.ht._ticker.done()

    async def test_configure_history_drops_repeats_and_is_capped(self, monkeypatch):
        import deepgram_sagemaker.handoff.transport as ht_module

        monkeypatch.setattr(ht_module, "MAX_CONFIGURE_HISTORY", 3)
        s = Session(1, make_script(1))
        msgs = [json.dumps({"type": "Configure", "n": n}) for n in (1, 1, 1, 2, 3, 4)]
        await s.run(before_audio=msgs)
        assert s.ht._configure_history == msgs[3:]

    async def test_credentials_resolve_off_the_loop_and_export_on_it(self, monkeypatch):
        import threading
        from types import SimpleNamespace

        import deepgram_sagemaker.handoff.transport as ht_module
        import deepgram_sagemaker.transport as base_module

        where: dict[str, Any] = {}

        def fake_resolve(region: str) -> Any:
            where["resolve"] = threading.current_thread()
            return SimpleNamespace(access_key="AK", secret_key="SK", token=None)

        def fake_export(frozen: Any) -> None:
            where["export"] = threading.current_thread()

        monkeypatch.setattr(ht_module, "resolve_credentials", fake_resolve)
        monkeypatch.setattr(base_module, "_export_credentials", fake_export)
        monkeypatch.setattr(base_module.SageMakerTransport, "_setup_credentials", lambda self: None)
        built: list[Any] = []

        async def no_connect(self: Any) -> None:  # no network in unit tests
            built.append(self)

        monkeypatch.setattr(base_module.SageMakerTransport, "connect", no_connect)
        ht = HandoffTransport(_cfg(), "v1/listen", "encoding=linear16&sample_rate=16000")
        ht._primary = ht_module._Stream(_Inner(), ht_module.StreamInfo(0, 0.0, ht_module.Role.PRIMARY), 0.0)
        ht._parser = ht_module.parser_for(ht._params)[0]
        ht._ring = ht_module.AudioRing(0)
        assert await ht._open_candidate()
        assert built
        assert where["resolve"] is not threading.main_thread()
        assert where["export"] is threading.main_thread()
        await ht.close()


async def test_next_stream_opens_while_only_keepalives_arrive():
    """No new audio across the open window (KeepAlive only) must not block the
    next stream, or the session would end at the SageMaker limit."""
    s = Session(40, make_script(40))
    step = int(CHUNK * BPS)
    for i in range(int(40 / CHUNK)):
        s.clock.t += CHUNK
        if i < 200:  # audio for 20 s, then KeepAlive only
            await s.ht.send(s.tape[i * step:(i + 1) * step])
        else:
            await s.ht.send(json.dumps({"type": "KeepAlive"}))
        s.ht._tick()
        await _settle()
    assert len(s.engines) == 2 and s.ht._candidate is not None
    await s.ht.close()


async def test_strategy_error_after_a_handoff_never_leaks_raw_results(caplog):
    caplog.set_level(logging.ERROR, logger="deepgram_sagemaker")
    s = Session(70, make_script(70))

    def break_strategy(i: int) -> None:
        if i == 600 and s.ht.handoff_count == 1:
            def boom(stream: Any, text: str) -> None:
                raise RuntimeError("strategy bug")
            s.ht._strategy.on_message = boom  # type: ignore[method-assign]

    await s.run(on_chunk=break_strategy)
    assert s.ht.handoff_count == 1 and s.ht._disabled_reason == "internal handoff error"
    assert all(m["metadata"]["request_id"] == "req-0" for m in s.finals())
    assert any("could not be mapped" in r.getMessage() for r in caplog.records)
