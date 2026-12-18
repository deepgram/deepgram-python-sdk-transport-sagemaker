"""Audio clock and ring buffer for stream handoff.

The handoff needs to know, for every byte the application sends, which point
of the audio timeline it belongs to. That is only possible for uncompressed
audio, where the byte rate is fixed:

* raw audio described by the query string (``encoding`` = ``linear16``,
  ``linear32``, ``mulaw`` or ``alaw`` plus ``sample_rate`` and ``channels``);
* a WAV container (no ``encoding`` parameter) carrying PCM, mu-law or A-law
  audio. The header is parsed from the first bytes, and the next stream is
  opened with explicit raw-audio parameters instead of a second header.

Compressed or other containerized audio (Opus, FLAC, Ogg, MP3, ...) cannot be
split at an arbitrary byte, so the handoff is disabled for those sessions.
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
    pairs += [("encoding", fmt.encoding), ("sample_rate", str(fmt.sample_rate)), ("channels", str(fmt.channels))]
    return urlencode(pairs)


def format_from_query(params: dict[str, str]) -> tuple[AudioFormat | None, str | None]:
    """Decide what the query string says about the audio.

    Returns ``(format, None)`` for raw audio, ``(None, None)`` when the audio
    is containerized and must be sniffed, and ``(None, reason)`` when the
    handoff cannot support the audio at all.
    """
    encoding = params.get("encoding")
    if not encoding:
        return None, None
    encoding = encoding.lower()
    if encoding not in RAW_BYTES_PER_SAMPLE:
        return None, f"encoding={encoding} is compressed; audio cannot be split between streams"
    try:
        sample_rate = int(params.get("sample_rate", ""))
    except ValueError:
        return None, f"encoding={encoding} without a valid sample_rate"
    try:
        channels = int(params.get("channels", "1") or "1")
    except ValueError:
        return None, "invalid channels parameter"
    if sample_rate <= 0 or channels <= 0:
        return None, "sample_rate and channels must be positive"
    return AudioFormat(encoding, sample_rate, channels), None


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
    """Keeps the most recent audio bytes, addressed by absolute byte offset."""

    def __init__(self, capacity: int) -> None:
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
        while self._chunks and self._size - len(self._chunks[0][1]) >= self.capacity:
            _, dropped = self._chunks.popleft()
            self._size -= len(dropped)

    def slice_from(self, offset: int) -> bytes:
        """Bytes from absolute ``offset`` (clamped to what is held) to the end."""
        offset = max(offset, self.start)
        out = bytearray()
        for chunk_start, chunk in self._chunks:
            chunk_end = chunk_start + len(chunk)
            if chunk_end <= offset:
                continue
            out += chunk[max(0, offset - chunk_start):]
        return bytes(out)
