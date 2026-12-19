"""Common interface of the audio parsers.

A parser reads the application's audio byte stream as it is sent and keeps:

* the audio time sent so far (:attr:`AudioParser.seconds`);
* *marks*: byte offsets where a new stream can start (a frame, page or block
  boundary), with the audio time at that point;
* the stream header, if the format has one, which a new stream needs before
  any audio (:meth:`AudioParser.header`).

When the transport opens the next stream, it asks for a :class:`Cut` at or
after a byte offset and sends the new stream ``header()`` and then the bytes
from the cut onward, passed through a :class:`Forwarder` that may rewrite
them (for example to restart page sequence numbers).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

# The engine analyses audio in 10 ms frames counted from the start of each
# stream. A new stream whose first sample is not on that grid, relative to
# the session, sees every frame shifted by a fraction of a frame and
# transcribes noticeably differently (measured: 9-12 differing words per
# minute of audio on the grid, 19-31 off it). Cuts are placed on the grid.
GRID = 0.01
# How far from the requested pre-roll start a cut may move to reach the grid.
GRID_SLACK = 3.0


def on_frame_grid(seconds: float) -> bool:
    """True when ``seconds`` is a whole number of :data:`GRID` frames."""
    frames = seconds / GRID
    return abs(frames - round(frames)) < 1e-4


@dataclass(frozen=True)
class Cut:
    """Where the next stream starts in the application's byte stream."""

    offset: int  # absolute byte offset of the first byte the new stream gets after the header
    time: float  # session audio time at that offset (seconds)
    shift: float  # seconds to add to the new stream's own timestamps


class Forwarder:
    """Passes the bytes from a cut onward to a new stream. The default passes
    them through unchanged."""

    def push(self, data: bytes) -> bytes:
        return data

    def flush(self) -> bytes:
        """Bytes still held at the end of the session."""
        return b""


class AudioParser:
    """Base class: one subclass per container or codec."""

    name = "audio"
    # True when each send() carries exactly one codec packet (raw Opus): the
    # new stream must get the same message boundaries.
    message_framed = False

    def __init__(self) -> None:
        self.end = 0  # bytes fed so far
        self.seconds = 0.0  # audio time of the complete units fed so far
        self.reason: str | None = None  # set when the audio cannot be handed off
        self.ready = False  # header parsed; cuts can be made
        self._marks: deque[tuple[int, float, float]] = deque()  # (offset, time, shift)

    # -- feeding -------------------------------------------------------
    def feed(self, data: bytes) -> None:
        raise NotImplementedError

    def fail(self, reason: str) -> None:
        if self.reason is None:
            self.reason = reason

    # -- the next stream ------------------------------------------------
    def header(self) -> bytes:
        return b""

    def next_query(self, query_string: str) -> str:
        return query_string

    def describe(self) -> str:
        return self.name

    def forwarder(self, cut: Cut) -> Forwarder:
        return Forwarder()

    def _mark(self, offset: int, time: float, shift: float | None = None) -> None:
        self._marks.append((offset, time, time if shift is None else shift))

    def cut(self, min_offset: int, at_time: float) -> Cut | None:
        """A mark at or after ``min_offset`` to start the next stream at.

        A mark whose ``shift`` is on the engine's frame grid (:data:`GRID`)
        and within :data:`GRID_SLACK` seconds of ``at_time`` comes first,
        the closest to ``at_time``. Failing that: the latest mark at most
        ``at_time`` (so the pre-roll is at least what was asked), else the
        first after it."""
        marks = [m for m in self._marks if m[0] >= min_offset]
        on_grid = [m for m in marks if on_frame_grid(m[2]) and abs(m[1] - at_time) <= GRID_SLACK]
        if on_grid:
            return Cut(*min(on_grid, key=lambda m: abs(m[1] - at_time)))
        before = [m for m in marks if m[1] <= at_time + 1e-6]
        if before:
            return Cut(*before[-1])
        return Cut(*marks[0]) if marks else None

    def keep_from(self, seconds_back: float) -> int:
        """Offset of the latest mark at least ``seconds_back`` before the end:
        bytes before it are no longer needed."""
        keep = self._marks[0][0] if self._marks else 0
        limit = self.seconds - seconds_back
        for offset, time, _ in self._marks:
            if time > limit:
                break
            keep = offset
        return keep

    def prune(self, offset: int) -> None:
        while self._marks and self._marks[0][0] < offset:
            self._marks.popleft()


class ByteBuffer:
    """Unconsumed bytes and the absolute offset of the first of them."""

    def __init__(self) -> None:
        self.data = bytearray()
        self.base = 0

    def __len__(self) -> int:
        return len(self.data)

    def append(self, data: bytes) -> None:
        self.data += data

    def consume(self, n: int) -> None:
        del self.data[:n]
        self.base += n
