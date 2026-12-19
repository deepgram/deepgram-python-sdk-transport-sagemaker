"""Audio parsers for stream handoff, one per container or codec.

:func:`parser_for` picks one from the query string; when the query string
names no encoding, :class:`DetectingParser` picks one from the first bytes.

Supported:

* raw ``linear16``, ``linear32``, ``mulaw``, ``alaw`` and ``g729``, and WAV
  files (:mod:`.pcm`);
* MP3, AAC in ADTS, and AMR-NB/AMR-WB (storage format or raw
  ``encoding=amr-nb|amr-wb``) (:mod:`.frames`);
* Ogg with Opus, Vorbis, FLAC or Speex, including ``encoding=ogg-opus``
  (:mod:`.ogg`);
* native FLAC, including ``encoding=flac`` (:mod:`.flac`);
* WebM/Matroska with one audio track (:mod:`.matroska`);
* raw Opus packets with ``encoding=opus``, one packet per message
  (:mod:`.opus`).

Not supported: raw ``speex`` (its packets carry no length or frame count, so
the byte stream cannot be split), MP4/M4A and other containers.
"""

from __future__ import annotations

from ..audio import RAW_BYTES_PER_SAMPLE, AudioFormat
from .base import AudioParser, Cut, Forwarder
from .flac import FlacParser
from .frames import AdtsParser, AmrParser, Mp3Parser
from .matroska import MatroskaParser
from .ogg import OggParser
from .opus import RawOpusParser
from .pcm import G729Parser, RawParser, WavParser

_SNIFF_BYTES = 12


def static_reason(params: dict[str, str]) -> str | None:
    """Why the query string alone rules out the handoff, or None."""
    _, reason = parser_for(params)
    return reason


def parser_for(params: dict[str, str]) -> tuple[AudioParser | None, str | None]:
    encoding = (params.get("encoding") or "").lower()
    if not encoding:
        return DetectingParser(), None
    if encoding in RAW_BYTES_PER_SAMPLE:
        try:
            sample_rate = int(params.get("sample_rate", ""))
            channels = int(params.get("channels", "1") or "1")
        except ValueError:
            return None, f"encoding={encoding} without a valid sample_rate or channels"
        if sample_rate <= 0 or channels <= 0:
            return None, "sample_rate and channels must be positive"
        return RawParser(AudioFormat(encoding, sample_rate, channels)), None
    if encoding == "g729":
        return G729Parser(), None
    if encoding == "flac":
        try:
            rate = int(params.get("sample_rate", "0") or "0")
        except ValueError:
            rate = 0
        return FlacParser(rate), None
    if encoding in ("amr-nb", "amr-wb"):
        return AmrParser(wideband=encoding == "amr-wb"), None
    if encoding == "ogg-opus":
        return OggParser(), None
    if encoding == "opus":
        # Ogg Opus is sent with encoding=opus too; tell them apart by the bytes.
        return DetectingParser(opus=True), None
    if encoding == "speex":
        return None, ("encoding=speex: raw Speex packets carry no length or frame count, so the audio "
                      "cannot be split between streams")
    return None, f"encoding={encoding} is not supported for handoff"


def detect(head: bytes, opus: bool = False) -> tuple[AudioParser | None, str | None]:
    """Pick a parser from the first bytes, or ``(None, None)`` for more bytes."""
    if opus:
        # Decided on the first message: raw Opus packets can be a few bytes.
        return (OggParser() if head.startswith(b"OggS") else RawOpusParser()), None
    if len(head) < _SNIFF_BYTES:
        return None, None
    if head.startswith(b"OggS"):
        return OggParser(), None
    if head.startswith(b"RIFF") and head[8:12] == b"WAVE":
        return WavParser(), None
    if head.startswith(b"fLaC"):
        return FlacParser(), None
    if head.startswith(b"\x1a\x45\xdf\xa3"):
        return MatroskaParser(), None
    if head.startswith(b"#!AMR"):
        return AmrParser(wideband=None), None
    if head.startswith(b"ID3") or (head[0] == 0xFF and head[1] & 0xE0 == 0xE0):
        if head[0] == 0xFF and head[1] & 0xF6 == 0xF0:
            return AdtsParser(), None
        # MP3 (an ID3 tag in front of AAC/ADTS is not recognized).
        return Mp3Parser(), None
    if head[4:8] == b"ftyp":
        return None, "MP4/M4A audio is not supported for handoff (its index cannot be split between streams)"
    if head.startswith(b"FORM"):
        return None, "AIFF audio is not supported for handoff"
    return None, "audio format not recognized; handoff supports WAV, MP3, AAC (ADTS), Ogg, FLAC, WebM and AMR"


class DetectingParser(AudioParser):
    """Buffers the first bytes, then hands everything to the right parser."""

    def __init__(self, opus: bool = False) -> None:
        super().__init__()
        self._opus = opus
        self._head = bytearray()
        self.inner: AudioParser | None = None

    def feed(self, data: bytes) -> None:
        if self.inner is None:
            self._head += data
            inner, reason = detect(bytes(self._head), self._opus)
            if reason is not None:
                self.fail(reason)
                return
            if inner is None:
                self.end += len(data)
                return
            self.inner = inner
            inner.feed(bytes(self._head))
            self._head = bytearray()
        else:
            self.inner.feed(data)
        self._sync()

    def _sync(self) -> None:
        inner = self.inner
        assert inner is not None
        self.end, self.seconds, self.ready = inner.end, inner.seconds, inner.ready
        self.message_framed = inner.message_framed
        if inner.reason is not None:
            self.fail(inner.reason)

    def header(self) -> bytes:
        return self.inner.header() if self.inner else b""

    def next_query(self, query_string: str) -> str:
        return self.inner.next_query(query_string) if self.inner else query_string

    def describe(self) -> str:
        return self.inner.describe() if self.inner else "undetected"

    def forwarder(self, cut: Cut) -> Forwarder:
        assert self.inner is not None
        return self.inner.forwarder(cut)

    def cut(self, min_offset: int, at_time: float) -> Cut | None:
        return self.inner.cut(min_offset, at_time) if self.inner else None

    def keep_from(self, seconds_back: float) -> int:
        return self.inner.keep_from(seconds_back) if self.inner else 0

    def prune(self, offset: int) -> None:
        if self.inner:
            self.inner.prune(offset)


__all__ = [
    "AdtsParser",
    "AmrParser",
    "AudioParser",
    "Cut",
    "DetectingParser",
    "FlacParser",
    "Forwarder",
    "G729Parser",
    "MatroskaParser",
    "Mp3Parser",
    "OggParser",
    "RawOpusParser",
    "RawParser",
    "WavParser",
    "detect",
    "parser_for",
    "static_reason",
]
