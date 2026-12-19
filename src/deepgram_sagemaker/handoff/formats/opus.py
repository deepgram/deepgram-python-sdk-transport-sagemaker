"""Raw Opus packets (``encoding=opus`` without a container).

Raw Opus has no framing of its own, so this assumes each message the
application sends carries exactly one Opus packet, and the next stream gets
the same messages. A packet's duration comes from its table-of-contents
byte (RFC 6716, section 3.1).
"""

from __future__ import annotations

from .base import AudioParser

# Frame duration in units of 2.5 ms for each TOC configuration number.
_FRAME_2_5MS = [4, 8, 16, 24] * 3 + [4, 8] * 2 + [1, 2, 4, 8] * 4


def opus_packet_seconds(packet: bytes) -> float | None:
    if not packet:
        return None
    toc = packet[0]
    frame = _FRAME_2_5MS[toc >> 3] * 0.0025
    code = toc & 3
    if code == 0:
        count = 1
    elif code in (1, 2):
        count = 2
    else:
        if len(packet) < 2:
            return None
        count = packet[1] & 0x3F
        if count == 0:
            return None
    seconds = frame * count
    return seconds if seconds <= 0.120 + 1e-9 else None


class RawOpusParser(AudioParser):
    name = "opus"
    message_framed = True

    def __init__(self) -> None:
        super().__init__()
        self.ready = True

    def feed(self, data: bytes) -> None:
        seconds = opus_packet_seconds(data)
        if seconds is None:
            self.fail("raw Opus message is not a valid Opus packet (one packet per message is required)")
            return
        self._mark(self.end, self.seconds)
        self.end += len(data)
        self.seconds += seconds

    def describe(self) -> str:
        return "raw Opus packets (one per message)"
