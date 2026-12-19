"""A transport that hands a long session over to fresh SageMaker streams.

SageMaker closes a bidirectional stream after 30 minutes. The
:class:`HandoffTransport` presents one transport to the SDK and owns one or
more inner :class:`~deepgram_sagemaker.transport.SageMakerTransport` streams:

1. The application talks to the *primary* stream. An audio parser for the
   container or codec (see :mod:`.formats`) tracks the audio time and the
   points where a new stream can start; the most recent seconds of bytes are
   kept in a ring buffer.
2. When the primary stream is ``max_stream_duration - handoff_max_overlap -
   15`` seconds old, a *candidate* stream is opened (pre-warm). It receives
   the stream header (if the format has one), the buffered pre-roll audio
   from a frame or page boundary, then the live audio in parallel with the
   primary stream.
3. The strategy for the API (see :mod:`.strategy`) aligns the results of the
   two streams, picks an anchor, emits the old stream's results up to the
   anchor and the new stream's results after it, and calls :meth:`cutover`.
4. The old stream stops getting audio, receives ``CloseStream``, and is
   drained and closed in the background.

The application sees one continuous session: all timestamps are on one audio
timeline that starts at the first byte of the session.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Callable

from ..config import SageMakerConfig
from ..transport import _TERMINAL, SageMakerTransport, _summarize, classify, logger, resolve_credentials
from .audio import AudioFormat, AudioRing, query_params
from .formats import AudioParser, Forwarder, parser_for
from .formats.base import GRID_SLACK
from .strategy import CutoverInfo, HandoffStrategy, Mode, Role, StreamInfo, strategy_for

# Delay before trying again when the candidate stream fails to open.
CANDIDATE_RETRY_DELAY = 5.0
# Consecutive next streams that fail (cannot open or report an error) before
# the handoff is turned off for the session.
MAX_CANDIDATE_FAILURES = 5
# Size of the pieces the pre-roll audio is sent in.
PREROLL_CHUNK_BYTES = 8192
# Audio that arrives without the parsed time moving, measured in bytes against
# the session's byte rate (not wall clock: an application may pause sending,
# and the first small chunk after a pause need not complete a page or frame).
# Past STALL_* the parser is taken to have lost its place; past STALE_* no
# next stream opens, because it would start from a stale point.
STALL_AUDIO_SECONDS, STALL_MIN_BYTES = 30.0, 1 << 20
STALE_AUDIO_SECONDS, STALE_MIN_BYTES = 5.0, 128 << 10
# Configure messages kept for replay to next streams.
MAX_CONFIGURE_HISTORY = 256
# A replacement stream that lasts this long (session clock) resets the retry
# count: later failures get the full max_retries / retry_budget again.
RECOVERY_STABLE_SECONDS = 10.0
# Audio kept back to where a replacement stream would start (the end of what
# is final), at most this many seconds.
RECOVERY_MAX_REWIND = 60.0
# Hard cap on buffered audio; reaching it turns the handoff off.
MAX_RING_BYTES = 256 << 20

InnerFactory = Callable[[str], Any]

_CLOSE_STREAM = json.dumps({"type": "CloseStream"})


class _Stream:
    """One inner stream plus its writer and reader tasks."""

    def __init__(self, transport: Any, info: StreamInfo, started: float) -> None:
        self.transport = transport
        self.info = info
        self.started = started
        self.offset_bytes = 0
        self.forwarder: Forwarder = Forwarder()
        self.queue: asyncio.Queue[tuple[Any, asyncio.Future[None] | None]] = asyncio.Queue()
        self.writer: asyncio.Task[None] | None = None
        self.reader: asyncio.Task[None] | None = None
        self.ended = False
        self.closed = False
        self.primed_at = 0.0
        self.dead: BaseException | None = None  # set when the writer has stopped
        self.reported = False  # a send failure was passed to the application
        self.delivered = False  # the stream has returned a message

    def enqueue(self, data: Any, want_result: bool = False) -> asyncio.Future[None] | None:
        fut: asyncio.Future[None] | None = asyncio.get_running_loop().create_future() if want_result else None
        if self.dead is not None:
            if fut is not None:
                fut.set_exception(self.dead)  # nothing will ever send it
            return fut
        self.queue.put_nowait((data, fut))
        return fut

    def discard_queue(self) -> list[Any]:
        """Drops queued sends as delivered (a replacement stream gets the
        audio from the ring buffer) and returns what was queued."""
        dropped = []
        while not self.queue.empty():
            data, fut = self.queue.get_nowait()
            dropped.append(data)
            if fut is not None and not fut.done():
                fut.set_result(None)
        return dropped

    def stop_writing(self, exc: BaseException) -> None:
        """Fails every queued and later send: no caller waits forever."""
        if self.dead is None:
            self.dead = exc
        while not self.queue.empty():
            _data, fut = self.queue.get_nowait()
            if fut is not None and not fut.done():
                fut.set_exception(self.dead)


class HandoffTransport(SageMakerTransport):
    """Drop-in :class:`SageMakerTransport` that survives the 30-minute
    SageMaker stream limit. Built by :class:`SageMakerTransportFactory` when
    ``SageMakerConfig.stream_handoff`` is on and the API has a strategy.

    It subclasses :class:`SageMakerTransport` only so existing code that
    checks the type or reads ``endpoint_name`` / ``invocation_path`` keeps
    working; the network work is done by the inner streams.
    """

    def __init__(
        self,
        config: SageMakerConfig,
        invocation_path: str,
        query_string: str,
        *,
        inner_factory: InnerFactory | None = None,
        clock: Callable[[], float] | None = None,
        tick_interval: float = 0.25,
    ) -> None:
        super().__init__(config, invocation_path, query_string)
        # Credentials for the next inner stream: None reuses what this
        # transport exported at construction (stream 0).
        self._next_credentials: Any = None
        self._inner_factory: InnerFactory = inner_factory or (
            lambda qs: SageMakerTransport(config, invocation_path, qs, reconnect_mid_stream=False,
                                          credentials=self._next_credentials)
        )
        # Credentials are resolved again for each next stream, so temporary
        # ones stay fresh hours into a session. boto3 blocks, so that runs in
        # a worker thread; the environment is written on the loop thread.
        self._resolve_in_thread = inner_factory is None
        self._clock = clock or time.monotonic
        self._tick_interval = tick_interval
        self._params = query_params(query_string)

        factory = strategy_for(invocation_path)
        self._strategy: HandoffStrategy = (
            factory(self, self._params) if factory is not None else HandoffStrategy(self, self._params)
        )
        parser, reason = parser_for(self._params)
        self._parser: AudioParser | None = parser
        if reason is None and factory is None:
            reason = f"no handoff strategy for {invocation_path}"
        if reason is None:
            reason = self._strategy.unsupported_reason()
        self._disabled_reason: str | None = None
        self._ring: AudioRing | None = AudioRing(0)
        self._format_logged = False
        self._last_seconds = 0.0
        self._bytes_at_advance = 0  # audio bytes received when the audio time last moved
        if reason is not None:
            self._disable(reason)

        # Results for the application. Unbounded, like a single stream's: the
        # application is expected to keep reading.
        self._out: asyncio.Queue[Any] = asyncio.Queue()
        self._eof = False
        self._started = False
        self._app_closed = False
        self._streams: list[_Stream] = []
        self._primary: _Stream | None = None
        self._candidate: _Stream | None = None
        self._connecting = False
        self._next_attempt = 0.0
        self._candidate_failures = 0
        self._failed: _Stream | None = None  # a primary that failed and is being replaced
        self._finished = False  # the end of the session (or its error) is queued
        self._recovery_attempts = 0  # replacement streams opened since the session was last stable
        self._recovery_began = 0.0  # time.monotonic() of the first of them
        self._hold_offset: int | None = None  # audio a replacement stream still needs
        self._replay_after: list[Any] = []  # Finalize / end of audio for the replacement stream
        self._open_error: BaseException | None = None  # why the last next stream failed to open
        self._next_index = 1
        self._open_task: asyncio.Task[Any] | None = None  # the scheduled next stream being opened
        self._configure_history: list[str] = []
        self._tasks: set[asyncio.Task[Any]] = set()
        self._ticker: asyncio.Task[None] | None = None
        self.handoff_count = 0

    # ------------------------------------------------------------------
    # HandoffHost interface (called by the strategy)

    def emit(self, message: str) -> None:
        self._out.put_nowait(message)

    def now(self) -> float:
        return self._clock()

    @property
    def agreement(self) -> float:
        return self._config.handoff_agreement

    def send_control(self, stream: StreamInfo, message: str) -> None:
        for s in self._streams:
            if s.info is stream and not s.closed:
                s.enqueue(message)

    def cutover(self, info: CutoverInfo) -> None:
        old, new = self._primary, self._candidate
        if old is None or new is None:
            return
        now = self.now()
        self._candidate_failures = 0
        old.info.role = Role.DRAINING
        new.info.role = Role.PRIMARY
        self._primary, self._candidate = new, None
        self.handoff_count += 1
        logger.info(
            "handoff #%d: %s after %.1fs of overlap, agreement %.1fs/%.1fs; stream %d (age %.1fs) -> "
            "stream %d (age %.1fs, audio offset %.3fs); anchor=%.3fs reason=%s matched=%d/%d words "
            "dropped_old=%d dropped_new=%d speaker_map=%s; final results behind live audio: old %.2fs, new %.2fs",
            self.handoff_count,
            "agreed" if info.agreed else "forced",
            now - new.primed_at,
            info.agreement,
            self._config.handoff_agreement,
            old.info.index,
            now - old.started,
            new.info.index,
            now - new.started,
            new.info.offset,
            info.anchor,
            info.reason,
            info.matched_words,
            info.compared_words,
            info.dropped_old,
            info.dropped_new,
            info.speaker_map,
            max(0.0, self.audio_seconds - info.old_final),
            max(0.0, self.audio_seconds - info.new_final),
        )
        if not old.ended:
            old.enqueue(_CLOSE_STREAM)
        self._spawn(self._drain(old))

    # ------------------------------------------------------------------
    # Audio accounting

    def _disable(self, reason: str) -> None:
        if self._disabled_reason is None:
            self._disabled_reason = reason
            if self._config.stream_handoff:
                logger.warning(
                    "stream handoff disabled for this session: %s; the stream will end at the "
                    "SageMaker limit of 30 minutes",
                    reason,
                )
        self._parser = None
        self._ring = None
        self._allow_inner_reconnect()
        # Turning the handoff off only stops new streams. A next stream that is
        # already open has lost its audio tracking, so it is abandoned; results
        # of a stream that already took over still go through the strategy.
        if getattr(self, "_candidate", None) is not None:
            self._abort_candidate(f"handoff disabled: {reason}", retry=False)

    def _account_audio(self, raw: bytes) -> None:
        parser, ring = self._parser, self._ring
        if self._disabled_reason is not None or parser is None or ring is None:
            return
        ring.append(raw)
        try:
            parser.feed(raw)
        except Exception as exc:  # noqa: BLE001 -- a parser bug must not break the session
            logger.exception("stream handoff: audio parser failed")
            self._disable(f"audio parser failed: {_summarize(exc)}")
            return
        if parser.reason is not None:
            self._disable(parser.reason)
            return
        if parser.ready and not self._format_logged:
            self._format_logged = True
            logger.info("stream handoff: audio is %s", parser.describe())
        if parser.seconds > self._last_seconds:
            self._last_seconds = parser.seconds
            self._bytes_at_advance = parser.end
        elif parser.ready and self._bytes_without_time() > self._byte_allowance(STALL_AUDIO_SECONDS, STALL_MIN_BYTES):
            self._disable(f"audio time stopped at {parser.seconds:.1f}s while audio kept arriving; "
                          "the audio parser may have lost its place")
            return
        # Keep the pre-roll plus a margin, and back to where a replacement
        # stream would start; never drop bytes a candidate may still need.
        back = self._config.handoff_preroll + GRID_SLACK + 1.0
        point = self._strategy.resume_point()
        if point is not None:
            back = max(back, min(parser.seconds - point + 2.0, RECOVERY_MAX_REWIND))
        keep = parser.keep_from(back)
        if self._candidate is not None:
            keep = min(keep, self._candidate.offset_bytes)
        if self._hold_offset is not None:
            keep = min(keep, self._hold_offset)
        ring.trim(keep)
        parser.prune(ring.start)
        if ring.end - ring.start > MAX_RING_BYTES:
            self._disable(f"more than {MAX_RING_BYTES >> 20} MiB of audio buffered")

    def _bytes_without_time(self) -> int:
        """Audio bytes received since the parsed audio time last moved."""
        return self._parser.end - self._bytes_at_advance if self._parser is not None else 0

    def _byte_allowance(self, seconds: float, minimum: int) -> int:
        """Bytes in ``seconds`` of audio at the session's byte rate so far."""
        if self._last_seconds <= 0:
            return minimum
        # The rate up to when the time last moved: later bytes would inflate it.
        return max(minimum, int(self._bytes_at_advance / self._last_seconds * seconds))

    @property
    def audio_seconds(self) -> float:
        """Audio sent so far, in seconds (0 until the format is known)."""
        return self._parser.seconds if self._parser is not None else 0.0

    # ------------------------------------------------------------------
    # Lifecycle

    def _spawn(self, coro: Any) -> asyncio.Task[Any]:
        task = asyncio.ensure_future(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _allow_inner_reconnect(self) -> None:
        """With the handoff off and no handoff done, the first stream is the
        whole session: let it reconnect on its own, as without the handoff."""
        primary = getattr(self, "_primary", None)
        if primary is not None and primary.info.index == 0 and not getattr(self, "handoff_count", 0) and hasattr(
                primary.transport, "_reconnect_mid_stream"):
            primary.transport._reconnect_mid_stream = True

    def _start(self) -> None:
        if self._started:
            return
        self._started = True
        s = _Stream(self._inner_factory(self.query_string), StreamInfo(0, 0.0, Role.PRIMARY), self.now())
        self._streams.append(s)
        self._primary = s
        if self._disabled_reason is not None:
            self._allow_inner_reconnect()
        s.writer = self._spawn(self._write_loop(s))
        s.reader = self._spawn(self._read_loop(s))
        if self._disabled_reason is None:
            self._ticker = self._spawn(self._tick_loop())

    async def _tick_loop(self) -> None:
        while not self._closed:
            await asyncio.sleep(self._tick_interval)
            try:
                self._tick()
            except Exception:  # noqa: BLE001 -- never let the ticker kill the session
                logger.exception("stream handoff: tick failed; disabling handoff")
                self._fail_safe()

    def _mode(self, age: float) -> Mode:
        cfg = self._config
        cand = self._candidate
        if age >= cfg.max_stream_duration:
            return Mode.FORCED
        if cand is not None and self.now() - cand.primed_at >= cfg.handoff_max_overlap:
            return Mode.FORCED
        return Mode.STRICT

    def _tick(self) -> None:
        if self._disabled_reason is not None or self._app_closed or self._closed or self._primary is None:
            return
        now = self.now()
        age = now - self._primary.started
        cfg = self._config
        open_at = cfg.handoff_open_at
        if (
            self._candidate is None
            and not self._connecting
            and self._failed is None
            and self._parser is not None
            and self._parser.ready
            and age >= open_at
            and now >= self._next_attempt
            # Audio that arrives without its time moving means a stale parser,
            # which would start the next stream from the wrong point. No new
            # audio at all (only KeepAlive) is fine.
            and self._bytes_without_time() <= self._byte_allowance(STALE_AUDIO_SECONDS, STALE_MIN_BYTES)
        ):
            self._connecting = True
            self._open_task = self._spawn(self._open_candidate())
        if self._candidate is not None:
            self._strategy.evaluate(self._mode(age))

    async def _open_candidate(self, start_at: float | None = None, recovery: bool = False,
                              deadline: float | None = None) -> bool:
        """Opens the next stream; True once it is open and primed. With
        ``recovery``, the primary has failed: the stream starts at
        ``start_at`` (session seconds), connecting stops at ``deadline``
        (``time.monotonic()``), and failures are not counted toward turning
        the handoff off (the caller retries)."""
        assert self._primary is not None and self._parser is not None and self._ring is not None
        index = self._next_index
        self._next_index += 1
        self._open_error = None
        qs = self._parser.next_query(self.query_string)
        try:
            if self._resolve_in_thread:
                self._next_credentials = await asyncio.to_thread(resolve_credentials, self.region)
            inner = self._inner_factory(qs)
        except Exception as exc:  # noqa: BLE001 -- retried later
            logger.warning("stream handoff: stream %d could not be created: %s", index, _summarize(exc))
            self._open_error = exc
            self._connecting = False
            if not recovery:
                self._count_candidate_failure()
                self._next_attempt = self.now() + CANDIDATE_RETRY_DELAY
            return False
        s = _Stream(inner, StreamInfo(index, 0.0, Role.CANDIDATE), self.now())
        primary = self._primary
        logger.info(
            "stream handoff: opening stream %d (stream %d is %.1fs old, %.1fs of audio sent)",
            index,
            primary.info.index,
            s.started - primary.started,
            self.audio_seconds,
        )
        try:
            connect = getattr(s.transport, "connect", None)
            if connect is not None:
                if deadline is None:
                    await connect()
                else:
                    await asyncio.wait_for(connect(), max(0.01, deadline - time.monotonic()))
        except asyncio.CancelledError:
            # The session is closing, or the primary failed: release the
            # half-open stream too.
            self._connecting = False
            self._spawn(self._close_inner(s))
            raise
        except Exception as exc:  # noqa: BLE001 -- retried later
            logger.warning("stream handoff: stream %d failed to open: %s", index, _summarize(exc))
            self._open_error = exc
            self._connecting = False
            if not recovery:
                self._count_candidate_failure()
                self._next_attempt = self.now() + CANDIDATE_RETRY_DELAY
            self._spawn(self._close_inner(s))
            return False
        self._connecting = False
        parser, ring = self._parser, self._ring
        if (self._closed or self._app_closed or self._disabled_reason is not None or self._primary is not primary
                or parser is None or ring is None or (not recovery and self._failed is not None)):
            # (A scheduled next stream that opens after the primary failed is
            # not used: the replacement starts further back.)
            self._spawn(self._close_inner(s))
            return False
        # Synchronous from here on: no audio can interleave with the pre-roll.
        target = parser.seconds - self._config.handoff_preroll
        if start_at is not None:
            target = min(target, start_at)
        cut = parser.cut(max(primary.offset_bytes, ring.start), max(0.0, target))
        if cut is None:
            logger.info("stream handoff: no point to start stream %d yet; retrying in 1s", index)
            self._next_attempt = self.now() + 1.0
            self._spawn(self._close_inner(s))
            return False
        s.offset_bytes = cut.offset
        s.info.offset = cut.shift
        s.info.live_from = parser.seconds
        s.forwarder = parser.forwarder(cut)
        for cfg in self._configure_history:
            s.enqueue(cfg)
            s.info.suppress_acks += 1
        header = parser.header()
        if header:
            s.enqueue(header)
        preroll_bytes = 0
        for chunk in ring.chunks_from(cut.offset):
            data = s.forwarder.push(chunk)
            preroll_bytes += len(chunk)
            if parser.message_framed:
                s.enqueue(data)
                continue
            for i in range(0, len(data), PREROLL_CHUNK_BYTES):
                s.enqueue(data[i:i + PREROLL_CHUNK_BYTES])
        self._streams.append(s)
        self._candidate = s
        s.primed_at = self.now()
        s.writer = self._spawn(self._write_loop(s))
        s.reader = self._spawn(self._read_loop(s))
        logger.info(
            "stream handoff: stream %d open after %.2fs; audio offset %.3fs, pre-roll %.2fs (%d bytes, "
            "header %d bytes), replayed %d Configure",
            index,
            self.now() - s.started,
            s.info.offset,
            parser.seconds - cut.time,
            preroll_bytes,
            len(header),
            len(self._configure_history),
        )
        self._strategy.begin(primary.info, s.info)
        return True

    # ------------------------------------------------------------------
    # Recovery: the primary failed with no next stream open

    def _handle_primary_failure(self, s: _Stream, exc: BaseException) -> bool:
        """Keeps the session going after the primary failed: cuts over to an
        open next stream, or opens a replacement. False when it cannot."""
        if self._closed or self._app_closed or self._finished or s is not self._primary:
            return False
        if self._failed is s:
            return True  # a recovery is already under way
        if self._candidate is not None:
            logger.warning("stream handoff: stream %d failed (%s); cutting over to stream %d now",
                           s.info.index, _summarize(exc), self._candidate.info.index)
            self._emergency()
            return self._primary is not s
        if classify(exc) == _TERMINAL:
            return False  # a new stream would be refused the same way
        if not s.delivered:
            return False  # the stream already used its own reconnects before its first message
        return self._start_recovery(s, exc)

    def _start_recovery(self, s: _Stream, exc: BaseException) -> bool:
        parser, ring = self._parser, self._ring
        if self._disabled_reason is not None or parser is None or ring is None or not parser.ready:
            return False
        point = self._strategy.resume_point()
        preroll_start = parser.seconds - self._config.handoff_preroll
        start_at = max(0.0, min(preroll_start, point - 1.0 if point is not None else preroll_start))
        cut = parser.cut(ring.start, start_at)
        if cut is not None and point is not None and cut.time > point + 0.05:
            logger.warning("stream handoff: audio from %.2fs is no longer buffered; results between %.2fs and %.2fs "
                           "may be missing", point, point, cut.time)
        self._hold_offset = cut.offset if cut is not None else ring.start
        if self._recovery_attempts == 0 or self.now() - s.started >= RECOVERY_STABLE_SECONDS:
            self._recovery_attempts = 0
            self._recovery_began = time.monotonic()
        task = self._open_task
        if self._connecting and task is not None and not task.done():
            # A scheduled next stream would start too late to replace this
            # one, and its connect could use up the retry budget: drop it.
            task.cancel()
            self._connecting = False
        self._failed = s
        self._replay_after = []
        for data in s.discard_queue():
            self._keep_for_replacement(data)
        logger.warning("stream handoff: stream %d failed (%s); opening a replacement stream from %.2fs of audio",
                       s.info.index, _summarize(exc), start_at)
        self._spawn(self._recover(s, exc, start_at))
        return True

    def _keep_for_replacement(self, data: Any) -> None:
        """A Finalize or the end of audio the failed stream never got goes to
        the replacement stream after its pre-roll."""
        if isinstance(data, (bytes, bytearray)):
            if not data:
                self._replay_after.append(b"")
        elif isinstance(data, str) and _message_type(data) == "Finalize":
            self._replay_after.append(data)

    async def _recover(self, failed: _Stream, exc: BaseException, start_at: float) -> None:
        """Opens a replacement stream, then cuts over to it at once. Attempts
        share ``max_retries`` and ``retry_budget`` with replacements that
        failed again soon after they opened."""
        cfg = self._config
        deadline = self._recovery_began + cfg.retry_budget
        give_up: BaseException | None = None
        while True:
            if self._closed or self._app_closed or self._primary is not failed:
                break
            attempts = self._recovery_attempts
            if attempts > cfg.max_retries or time.monotonic() >= deadline:
                give_up = exc
                break
            if attempts > 0:
                await asyncio.sleep(min(self._compute_backoff(attempts - 1), max(0.0, deadline - time.monotonic())))
                if self._closed or self._app_closed or self._primary is not failed:
                    break
            self._recovery_attempts += 1
            if await self._open_candidate(start_at, recovery=True, deadline=deadline):
                self._emergency()
                if self._primary is not failed and self._primary is not None:
                    for data in self._replay_after:
                        self._primary.enqueue(data)
                self._replay_after = []
                break
            if self._open_error is not None and classify(self._open_error) == _TERMINAL:
                give_up = self._open_error
                break
        self._hold_offset = None
        if self._primary is failed:
            self._failed = None
            if give_up is not None:
                logger.warning("stream handoff: no working replacement for stream %d after %d attempts in %.1fs",
                               failed.info.index, self._recovery_attempts, time.monotonic() - self._recovery_began)
                self._finish(exc)
            elif not self._closed and not self._finished:
                self._finish(None)  # the application closed the stream meanwhile
        else:
            self._failed = None

    def _abort_candidate(self, reason: str, retry: bool = True) -> None:
        s = self._candidate
        if s is None:
            return
        self._candidate = None
        logger.warning("stream handoff: abandoning stream %d: %s", s.info.index, reason)
        try:
            self._strategy.abort(s.info)
        finally:
            if retry:
                self._next_attempt = self.now() + CANDIDATE_RETRY_DELAY
            self._spawn(self._close_inner(s))

    def _count_candidate_failure(self) -> None:
        self._candidate_failures += 1
        if self._candidate_failures >= MAX_CANDIDATE_FAILURES:
            self._disable(f"{self._candidate_failures} next streams in a row failed")

    def _fail_safe(self) -> None:
        """A strategy error must not break the session: keep the primary."""
        self._disable("internal handoff error")
        if self._candidate is not None:
            self._abort_candidate("internal handoff error", retry=False)

    async def _drain(self, s: _Stream) -> None:
        if s.reader is not None and not s.ended:
            try:
                await asyncio.wait_for(asyncio.shield(s.reader), timeout=self._config.handoff_drain_timeout)
            except asyncio.TimeoutError:
                logger.warning("stream handoff: stream %d did not finish draining in %.1fs; closing it",
                               s.info.index, self._config.handoff_drain_timeout)
            except Exception:  # noqa: BLE001 -- reader errors are logged by the reader
                pass
        await self._close_inner(s)

    async def _close_inner(self, s: _Stream) -> None:
        if s.closed:
            return
        s.closed = True
        current = asyncio.current_task()
        for task in (s.writer, s.reader):
            if task is not None and task is not current and not task.done():
                task.cancel()
        s.stop_writing(RuntimeError("Transport is closed"))  # also if the writer never started
        try:
            await s.transport.close()
        except Exception as exc:  # noqa: BLE001
            logger.warning("stream handoff: closing stream %d failed: %s", s.info.index, _summarize(exc))
        logger.info("stream handoff: stream %d closed", s.info.index)

    # ------------------------------------------------------------------
    # Inner stream I/O

    async def _write_loop(self, s: _Stream) -> None:
        stopped: BaseException = RuntimeError("Transport is closed")
        try:
            while True:
                data, fut = await s.queue.get()
                try:
                    await s.transport.send(data)
                except asyncio.CancelledError:
                    if fut is not None and not fut.done():
                        fut.set_exception(stopped)  # the stream was closed mid-send
                    raise
                except Exception as exc:  # noqa: BLE001
                    if s.info.role is Role.PRIMARY and self._handle_primary_failure(s, exc):
                        # The audio is in the ring buffer and reaches the next stream.
                        if fut is not None and not fut.done():
                            fut.set_result(None)
                        if self._failed is s:
                            self._keep_for_replacement(data)
                            for queued in s.discard_queue():
                                self._keep_for_replacement(queued)
                        else:
                            s.discard_queue()
                        continue
                    if fut is not None and not fut.done():
                        fut.set_exception(exc)
                        continue
                    if s.info.role is Role.CANDIDATE and s is self._candidate:
                        self._abort_candidate(f"send failed: {_summarize(exc)}")
                        stopped = exc
                        return
                    if s.info.role is Role.PRIMARY:
                        # Pass the failure on once and keep serving the queue:
                        # later sends get their own error instead of hanging.
                        if not s.reported:
                            s.reported = True
                            self._finish(exc)
                        continue
                    logger.info("stream handoff: send to draining stream %d failed: %s", s.info.index,
                                _summarize(exc))
                    stopped = exc
                    return
                else:
                    if fut is not None and not fut.done():
                        fut.set_result(None)
        finally:
            s.stop_writing(stopped)

    async def _read_loop(self, s: _Stream) -> None:
        try:
            while True:
                msg = await s.transport.recv()
                if msg is None:
                    break
                s.delivered = True
                self._dispatch(s, msg)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            s.ended = True
            self._on_stream_failed(s, exc)
            return
        s.ended = True
        self._on_stream_ended(s)

    def _dispatch(self, s: _Stream, msg: Any) -> None:
        if not isinstance(msg, str):
            if s.info.role is Role.PRIMARY:
                self._out.put_nowait(msg)
            return
        if self._disabled_reason is not None and self._candidate is None and s.info.index == 0:
            # No handoff has happened: the first stream's results are the session's.
            if s.info.role is Role.PRIMARY:
                self._out.put_nowait(msg)
            return
        if s.info.role is Role.CANDIDATE and '"Error"' in msg and s is self._candidate:
            try:
                data = json.loads(msg)
            except ValueError:
                data = None
            if isinstance(data, dict) and data.get("type") == "Error":
                # Never cut over to a stream that rejected the session.
                self._count_candidate_failure()
                self._abort_candidate(f"it returned an error: {data.get('description') or data.get('message')}")
                return
        try:
            self._strategy.on_message(s.info, msg)
        except Exception:  # noqa: BLE001
            logger.exception("stream handoff: strategy failed on a message; disabling handoff")
            self._fail_safe()
            if s.info.role is Role.PRIMARY:
                if s.info.index == 0:
                    self._out.put_nowait(msg)  # the first stream's timeline is the session's
                else:
                    # Unshifted, it would carry the wrong times and request id.
                    logger.error("stream handoff: dropped a message of stream %d that could not be mapped "
                                 "onto the session", s.info.index)

    def _on_stream_ended(self, s: _Stream) -> None:
        if self._closed or s is self._failed:
            return
        role = s.info.role
        if role is Role.DRAINING:
            logger.info("stream handoff: stream %d drained", s.info.index)
            return
        if role is Role.CANDIDATE:
            if s is self._candidate:
                self._abort_candidate("stream ended before cutover")
            return
        if self._candidate is not None and not self._app_closed:
            logger.warning("stream handoff: stream %d ended unexpectedly; cutting over to stream %d now",
                           s.info.index, self._candidate.info.index)
            self._emergency()
            if self._primary is not s:
                return
        self._finish(None)

    def _on_stream_failed(self, s: _Stream, exc: BaseException) -> None:
        if self._closed or s is self._failed:
            return
        role = s.info.role
        if role is Role.DRAINING:
            logger.info("stream handoff: draining stream %d ended with error: %s", s.info.index, _summarize(exc))
            return
        if role is Role.CANDIDATE:
            if s is self._candidate:
                self._abort_candidate(f"stream error: {_summarize(exc)}")
            return
        if self._handle_primary_failure(s, exc):
            return
        self._finish(exc)

    def _emergency(self) -> None:
        try:
            self._strategy.emergency()
        except Exception:  # noqa: BLE001
            logger.exception("stream handoff: emergency cutover failed")

    def _finish(self, item: Any) -> None:
        self._finished = True
        if self._ticker is not None:
            self._ticker.cancel()  # the session has ended: no more handoffs
        self._out.put_nowait(item if item is not None else None)
        if item is not None:
            self._out.put_nowait(None)

    # ------------------------------------------------------------------
    # AsyncTransport protocol

    async def connect(self) -> None:
        self._start()

    async def send(self, data: Any) -> None:
        if self._closed:
            raise RuntimeError("Transport is closed")
        self._start()
        primary = self._primary
        assert primary is not None
        candidate = self._candidate
        if primary is self._failed:
            self._send_during_recovery(data)
            return
        if isinstance(data, (bytes, bytearray)):
            raw = bytes(data)
            if not raw:
                fut = primary.enqueue(raw, want_result=True)
                assert fut is not None
                await fut
                return
            self._account_audio(raw)
            if candidate is not None:
                cand_data = candidate.forwarder.push(raw)
                if cand_data:
                    candidate.enqueue(cand_data)
            # A forwarder may hold bytes until a page or frame is complete.
            # Never send an empty message: the API reads it as end of stream.
            data = primary.forwarder.push(raw)
            if not data:
                return
            fut = primary.enqueue(data, want_result=True)
            assert fut is not None
            await fut
            return
        text = data if isinstance(data, str) else json.dumps(data) if isinstance(data, dict) else None
        if text is None:
            fut = primary.enqueue(data, want_result=True)
            assert fut is not None
            await fut
            return
        msg_type = _message_type(text)
        if msg_type == "CloseStream":
            self._app_closed = True
            if candidate is not None:
                self._abort_candidate("application closed the stream", retry=False)
            rest = primary.forwarder.flush()
            if rest:
                primary.enqueue(rest)
        elif msg_type == "Configure":
            self._remember_configure(text)
            if candidate is not None:
                candidate.enqueue(text)
                candidate.info.suppress_acks += 1
        elif candidate is not None:
            candidate.enqueue(text)
        fut = primary.enqueue(text, want_result=True)
        assert fut is not None
        await fut

    def _remember_configure(self, text: str) -> None:
        """Replayed in order to every next stream. Repeats of the latest one
        change nothing; past the cap the oldest are dropped."""
        if not self._configure_history or self._configure_history[-1] != text:
            self._configure_history.append(text)
            if len(self._configure_history) > MAX_CONFIGURE_HISTORY:
                del self._configure_history[0]
                logger.warning("stream handoff: more than %d Configure messages; the oldest is not "
                               "replayed to next streams", MAX_CONFIGURE_HISTORY)

    def _send_during_recovery(self, data: Any) -> None:
        """The primary failed and a replacement is opening: audio waits in the
        ring buffer, a Configure in the replay history."""
        if isinstance(data, (bytes, bytearray)):
            if data:
                self._account_audio(bytes(data))
            else:
                self._replay_after.append(b"")  # end of audio: sent after the replacement's pre-roll
            return
        text = data if isinstance(data, str) else json.dumps(data) if isinstance(data, dict) else None
        msg_type = _message_type(text) if text is not None else None
        if msg_type == "Finalize":
            assert text is not None
            self._replay_after.append(text)
        elif msg_type == "Configure":
            assert text is not None
            self._remember_configure(text)
        elif msg_type == "CloseStream":
            # Nothing is left to flush: end the session with what it has.
            logger.warning("stream handoff: the application closed the stream while stream %d was being "
                           "replaced; results after its failure are lost", self._primary.info.index
                           if self._primary is not None else -1)
            self._app_closed = True
            self._finish(None)
        # KeepAlive and other control messages have no stream to go to.

    async def recv(self) -> Any:
        if self._eof:
            return None
        if self._closed and self._out.empty():
            return None
        self._start()
        item = await self._out.get()
        if item is None:
            self._eof = True
            return None
        if isinstance(item, BaseException):
            raise item
        return item

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._ticker is not None:
            self._ticker.cancel()
        await asyncio.gather(*(self._close_inner(s) for s in self._streams), return_exceptions=True)
        for task in list(self._tasks):
            if task is not asyncio.current_task() and not task.done():
                task.cancel()
        self._out.put_nowait(None)
        logger.info("Closed SageMaker session: %s (%d handoffs)", self.endpoint_name, self.handoff_count)


def _message_type(text: str) -> str | None:
    try:
        msg = json.loads(text)
    except (ValueError, TypeError):
        return None
    if isinstance(msg, dict):
        t = msg.get("type")
        return t if isinstance(t, str) else None
    return None


__all__ = ["HandoffTransport", "AudioFormat"]
