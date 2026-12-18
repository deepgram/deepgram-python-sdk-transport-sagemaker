"""Fixed-rate audio: raw PCM, mu-law and A-law, WAV files, and G.729.

The byte rate is constant, so any frame boundary is a cut point. A WAV
header is parsed from the first bytes; the next stream is opened with
explicit raw-audio parameters instead of a second header.
"""

from __future__ import annotations

import math

from ..audio import AudioFormat, parse_wav_header, with_raw_format
from .base import GRID, AudioParser, Cut


class FixedRateParser(AudioParser):
    """``frame_bytes`` bytes per ``frame_seconds`` of audio, after
    ``data_offset`` header bytes."""

    def __init__(self, name: str, frame_bytes: int, frame_seconds: float, data_offset: int = 0) -> None:
        super().__init__()
        self.name = name
        self.frame_bytes = frame_bytes
        self.frame_seconds = frame_seconds
        self.data_offset = data_offset
        self.ready = True

    def feed(self, data: bytes) -> None:
        self.end += len(data)
        self.seconds = max(0, self.end - self.data_offset) // self.frame_bytes * self.frame_seconds

    @property
    def grid_frames(self) -> int:
        """Frames per step of the engine's frame grid (see ``base.GRID``)."""
        rate = round(1 / self.frame_seconds)
        if abs(rate * self.frame_seconds - 1) > 1e-9:
            return 1
        return rate // math.gcd(rate, round(1 / GRID))

    def _offset_at(self, time: float) -> int:
        frames = max(0, math.ceil(time / self.frame_seconds - 1e-6))
        return self.data_offset + frames * self.frame_bytes

    def cut(self, min_offset: int, at_time: float) -> Cut | None:
        """The grid point at or before ``at_time``, moved forward by whole
        grid steps if it is before ``min_offset``."""
        step = self.grid_frames * self.frame_bytes
        floor_at = self.data_offset + max(0, int(at_time / self.frame_seconds + 1e-6)) // self.grid_frames * step
        offset = max(min_offset, self.data_offset, floor_at)
        rel = offset - self.data_offset
        offset = self.data_offset + -(-rel // step) * step  # round up to a grid point
        if offset > self.end:
            return None
        time = (offset - self.data_offset) // self.frame_bytes * self.frame_seconds
        return Cut(offset, time, time)

    def keep_from(self, seconds_back: float) -> int:
        return max(self.data_offset, self._offset_at(self.seconds - seconds_back) - self.frame_bytes)

    def prune(self, offset: int) -> None:
        pass


class RawParser(FixedRateParser):
    """Raw audio described by the query string."""

    def __init__(self, fmt: AudioFormat) -> None:
        super().__init__(fmt.encoding, fmt.frame_bytes, 1.0 / fmt.sample_rate)
        self.fmt = fmt

    def describe(self) -> str:
        return f"raw {self.fmt.encoding}, {self.fmt.sample_rate} Hz, {self.fmt.channels} ch"


class WavParser(FixedRateParser):
    """A WAV file: the header comes first, then fixed-rate samples."""

    def __init__(self) -> None:
        super().__init__("wav", 1, 1.0)
        self.ready = False
        self.fmt: AudioFormat | None = None
        self._head = bytearray()

    def feed(self, data: bytes) -> None:
        if self.fmt is None:
            self._head += data
            fmt, data_offset, reason = parse_wav_header(bytes(self._head))
            if reason is not None:
                self.fail(reason)
                return
            if fmt is None or data_offset is None:
                self.end += len(data)
                return
            self.fmt, self.data_offset = fmt, data_offset
            self.frame_bytes, self.frame_seconds = fmt.frame_bytes, 1.0 / fmt.sample_rate
            self.ready = True
            self._head = bytearray()
        super().feed(data)

    def next_query(self, query_string: str) -> str:
        assert self.fmt is not None
        return with_raw_format(query_string, self.fmt)

    def describe(self) -> str:
        fmt = self.fmt
        return f"WAV ({fmt.encoding}, {fmt.sample_rate} Hz, {fmt.channels} ch)" if fmt else "WAV"


class G729Parser(FixedRateParser):
    """Raw G.729: 10-byte frames of 10 ms. Assumes no Annex B silence frames
    (those are 2 bytes and would break the fixed rate)."""

    def __init__(self) -> None:
        super().__init__("g729", 10, 0.010)

    def describe(self) -> str:
        return "raw G.729 (10-byte frames)"
