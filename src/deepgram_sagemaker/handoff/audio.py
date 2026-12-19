"""Shared audio helpers for stream handoff: raw-audio formats, WAV header
parsing, query-string helpers, and the ring buffer of recent bytes.

The per-format parsers that track audio time and cut points live in
:mod:`.formats`.
"""

from __future__ import annotations

import struct
from collections import deque
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode

RAW_BYTES_PER_SAMPLE = {"linear16": 2, "linear32": 4, "mulaw": 1, "alaw": 1}

# Largest header prefix we are willing to buffer while looking for the WAV
# ``data`` chunk.
_MAX_HEADER_SNIFF = 64 * 1024

_WAV_FORMATS = {1: "pcm", 3: "float", 6: "alaw", 7: "mulaw", 0xFFFE: "extensible"}


@dataclass(frozen=True)
class AudioFormat:
    """Byte layout of uncompressed audio."""

    encoding: str
    sample_rate: int
    channels: int

    @property
    def frame_bytes(self) -> int:
        return RAW_BYTES_PER_SAMPLE[self.encoding] * self.channels

    @property
    def bytes_per_second(self) -> int:
        return self.frame_bytes * self.sample_rate

    def align(self, n: int) -> int:
        """Round a byte count down to a whole frame."""
        return n - (n % self.frame_bytes)


def query_params(query_string: str) -> dict[str, str]:
    """Last value wins, matching how the API reads repeated scalar params."""
    return {k: v for k, v in parse_qsl(query_string, keep_blank_values=True)}


def with_raw_format(query_string: str, fmt: AudioFormat) -> str:
    """Return ``query_string`` with explicit raw-audio parameters."""
    pairs = [(k, v) for k, v in parse_qsl(query_string, keep_blank_values=True)
             if k not in ("encoding", "sample_rate", "channels")]
    pairs += [("encoding", fmt.encoding), ("sample_rate", str(fmt.sample_rate))]
    if fmt.channels != 1:  # 1 is the default; Flux STT rejected sessions that sent it
        pairs.append(("channels", str(fmt.channels)))
    return urlencode(pairs)


def parse_wav_header(data: bytes) -> tuple[AudioFormat | None, int | None, str | None]:
    """Parse a RIFF/WAVE header.

    Returns ``(format, data_offset, None)`` on success, ``(None, None, None)``
    if more bytes are needed, or ``(None, None, reason)`` if the audio is not
    a supported WAV file.
    """
    if len(data) < 12:
        if b"RIFF"[: len(data)] != data[:4]:
            return None, None, "audio has no encoding parameter and is not a WAV file"
        return None, None, None
    if data[0:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None, None, "audio has no encoding parameter and is not a WAV file"
    pos = 12
    fmt: AudioFormat | None = None
    while True:
        if pos + 8 > len(data):
            break
        chunk_id = data[pos:pos + 4]
        (size,) = struct.unpack_from("<I", data, pos + 4)
        body = pos + 8
        if chunk_id == b"fmt ":
            if body + 16 > len(data):
                break
            audio_format, channels, sample_rate, _, _, bits = struct.unpack_from("<HHIIHH", data, body)
            if audio_format == 0xFFFE and body + 26 <= len(data):
                # WAVE_FORMAT_EXTENSIBLE: the real format is the first two
                # bytes of the sub-format GUID.
                (audio_format,) = struct.unpack_from("<H", data, body + 24)
            kind = _WAV_FORMATS.get(audio_format)
            if kind == "pcm" and bits == 16:
                encoding = "linear16"
            elif kind == "pcm" and bits == 32:
                encoding = "linear32"
            elif kind == "mulaw" and bits == 8:
                encoding = "mulaw"
            elif kind == "alaw" and bits == 8:
                encoding = "alaw"
            else:
                return None, None, f"WAV format {audio_format} with {bits}-bit samples is not supported for handoff"
            if channels <= 0 or sample_rate <= 0:
                return None, None, "WAV header has no channels or sample rate"
            fmt = AudioFormat(encoding, sample_rate, channels)
        elif chunk_id == b"data":
            if fmt is None:
                return None, None, "WAV data chunk before fmt chunk"
            return fmt, body, None
        pos = body + size + (size & 1)
    if len(data) > _MAX_HEADER_SNIFF:
        return None, None, "WAV header too large"
    return None, None, None


class AudioRing:
    """Recent audio bytes, addressed by absolute byte offset. The chunks are
    kept as sent, so message boundaries survive (raw Opus needs them)."""

    def __init__(self, capacity: int = 0) -> None:
        # capacity > 0 drops the oldest chunks beyond that many bytes;
        # 0 keeps everything until trim().
        self.capacity = max(0, capacity)
        self._chunks: deque[tuple[int, bytes]] = deque()
        self._size = 0
        self.end = 0  # absolute offset one past the last byte appended

    @property
    def start(self) -> int:
        """Absolute offset of the oldest byte still held."""
        return self.end - self._size

    def append(self, data: bytes) -> None:
        if not data:
            return
        self._chunks.append((self.end, data))
        self._size += len(data)
        self.end += len(data)
        if self.capacity:
            while self._chunks and self._size - len(self._chunks[0][1]) >= self.capacity:
                _, dropped = self._chunks.popleft()
                self._size -= len(dropped)

    def trim(self, offset: int) -> None:
        """Drop whole chunks that end at or before ``offset``."""
        while self._chunks and self._chunks[0][0] + len(self._chunks[0][1]) <= offset:
            _, dropped = self._chunks.popleft()
            self._size -= len(dropped)

    def chunks_from(self, offset: int) -> list[bytes]:
        """The chunks from absolute ``offset`` (clamped to what is held) to the
        end; the first one is cut at ``offset``."""
        offset = max(offset, self.start)
        out = []
        for chunk_start, chunk in self._chunks:
            chunk_end = chunk_start + len(chunk)
            if chunk_end <= offset:
                continue
            out.append(chunk[max(0, offset - chunk_start):])
        return out

    def slice_from(self, offset: int) -> bytes:
        """Bytes from absolute ``offset`` (clamped to what is held) to the end."""
        return b"".join(self.chunks_from(offset))
