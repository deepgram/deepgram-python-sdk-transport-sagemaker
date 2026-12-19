"""Native FLAC (``fLaC`` stream, or raw frames with ``encoding=flac``).

The next stream gets the ``fLaC`` marker and metadata blocks (STREAMINFO
and the rest), then frames from a frame boundary on. FLAC frames carry no
length: a frame ends where the next frame header starts. A header is found
by its sync code and accepted only when its CRC-8 is valid and its frame or
sample number follows the previous frame's.

Each frame header carries its frame number (fixed block size) or first
sample number (variable block size). The frames the next stream gets are
renumbered from zero and their CRCs recomputed, so the new stream looks like
a file that starts at the cut. Because a frame is complete only once the
next header arrives, the new stream receives audio one frame late.
"""

from __future__ import annotations

from collections import deque

from .base import AudioParser, ByteBuffer, Cut, Forwarder

_BLOCK = {1: 192, 2: 576, 3: 1152, 4: 2304, 5: 4608, 8: 256, 9: 512, 10: 1024, 11: 2048, 12: 4096,
          13: 8192, 14: 16384, 15: 32768}
_RATES = {1: 88200, 2: 176400, 3: 192000, 4: 8000, 5: 16000, 6: 22050, 7: 24000, 8: 32000, 9: 44100,
          10: 48000, 11: 96000}


def _crc8(data: bytes | bytearray) -> int:
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def _crc16_table() -> list[int]:
    out = []
    for i in range(256):
        r = i << 8
        for _ in range(8):
            r = ((r << 1) ^ 0x8005) if r & 0x8000 else (r << 1)
        out.append(r & 0xFFFF)
    return out


_CRC16 = _crc16_table()


def crc16(data: bytes | bytearray) -> int:
    crc = 0
    for byte in data:
        crc = ((crc << 8) & 0xFFFF) ^ _CRC16[(crc >> 8) ^ byte]
    return crc


def _utf8_number(b: bytes | bytearray, pos: int) -> tuple[int, int] | None:
    """FLAC's UTF-8-like coded number at ``pos``: ``(value, length)``."""
    if pos >= len(b):
        return None
    first = b[pos]
    if first < 0x80:
        return first, 1
    n = 0
    mask = 0x80
    while first & mask:
        n += 1
        mask >>= 1
    if n < 2 or n > 7 or pos + n > len(b):
        return None
    value = first & (mask - 1)
    for i in range(1, n):
        c = b[pos + i]
        if c & 0xC0 != 0x80:
            return None
        value = (value << 6) | (c & 0x3F)
    return value, n


def _encode_utf8_number(value: int) -> bytes:
    if value < 0x80:
        return bytes([value])
    for n in range(2, 8):
        if value < (1 << (5 * n + 1)):
            break
    out = []
    for _ in range(n - 1):
        out.append(0x80 | (value & 0x3F))
        value >>= 6
    lead = (0xFF << (8 - n)) & 0xFF
    out.append(lead | value)
    return bytes(reversed(out))


class FrameHeader:
    __slots__ = ("variable", "number", "block", "rate", "length", "number_at", "number_len")

    def __init__(self, variable: bool, number: int, block: int, rate: int, length: int, number_at: int,
                 number_len: int) -> None:
        self.variable, self.number, self.block, self.rate = variable, number, block, rate
        self.length, self.number_at, self.number_len = length, number_at, number_len


def parse_frame_header(b: bytes | bytearray, stream_rate: int) -> FrameHeader | None:
    if len(b) < 6 or b[0] != 0xFF or (b[1] & 0xFE) != 0xF8:
        return None
    variable = bool(b[1] & 1)
    bs_code, sr_code = b[2] >> 4, b[2] & 0xF
    if bs_code == 0 or sr_code == 15 or (b[3] & 1) or ((b[3] >> 1) & 7) in (3, 7) or (b[3] >> 4) > 10:
        return None
    num = _utf8_number(b, 4)
    if num is None:
        return None
    number, nlen = num
    pos = 4 + nlen
    if bs_code == 6:
        if pos + 1 > len(b):
            return None
        block, pos = b[pos] + 1, pos + 1
    elif bs_code == 7:
        if pos + 2 > len(b):
            return None
        block, pos = (b[pos] << 8 | b[pos + 1]) + 1, pos + 2
    else:
        block = _BLOCK[bs_code]
    if sr_code == 0:
        rate = stream_rate
    elif sr_code in _RATES:
        rate = _RATES[sr_code]
    elif sr_code == 12:
        if pos + 1 > len(b):
            return None
        rate, pos = b[pos] * 1000, pos + 1
    else:
        if pos + 2 > len(b):
            return None
        v = b[pos] << 8 | b[pos + 1]
        rate, pos = (v if sr_code == 13 else v * 10), pos + 2
    if pos >= len(b) or _crc8(b[:pos]) != b[pos]:
        return None
    if rate <= 0:
        return None
    return FrameHeader(variable, number, block, rate, pos + 1, 4, nlen)


# Longest frame header: 2 sync + 2 + 7 number + 2 block + 2 rate + 1 CRC.
_MAX_HEADER = 16
MAX_FRAME = 1 << 20


def _verbatim_bound(header: bytes | bytearray, block: int) -> int:
    """Upper bound of a frame's size: its samples stored uncompressed (the
    channel and bit-depth codes in the frame header), plus headers and padding."""
    ch_code, bps_code = header[3] >> 4, (header[3] >> 1) & 7
    channels = ch_code + 1 if ch_code < 8 else 2
    bits = {1: 8, 2: 12, 4: 16, 5: 20, 6: 24}.get(bps_code, 32)
    # Side channels in stereo modes take one extra bit per sample.
    return block * channels * (bits + 1) // 8 + 1024


class FlacParser(AudioParser):
    name = "flac"

    def __init__(self, sample_rate: int = 0) -> None:
        super().__init__()
        self._buf = ByteBuffer()
        self._header = bytearray()
        self._meta_done = False
        self._started = False
        self.rate = sample_rate
        self._fixed_block = 0
        self._cur: FrameHeader | None = None  # header of the frame at the buffer start
        self._sample = 0  # first sample of the current frame
        # Completed frames: (start, end, header length, number offset, number length, variable)
        self.frames: deque[tuple[int, int]] = deque()

    def feed(self, data: bytes) -> None:
        self.end += len(data)
        buf = self._buf
        buf.append(data)
        if not self._started:
            if len(buf) < 4:
                return
            self._started = True
            if buf.data[:4] != b"fLaC":
                self._meta_done = True  # raw frames
                if not self.rate:
                    self.rate = 0
        while not self._meta_done and self.reason is None:
            if len(self._header) == 0:
                if len(buf) < 4:
                    return
                self._header += buf.data[:4]
                buf.consume(4)
                continue
            if len(buf) < 4:
                return
            last, kind = buf.data[0] & 0x80, buf.data[0] & 0x7F
            size = int.from_bytes(buf.data[1:4], "big")
            if len(buf) < 4 + size:
                return
            block = bytes(buf.data[:4 + size])
            if kind == 0 and size >= 34:  # STREAMINFO
                info = block[4:]
                min_bs, max_bs = info[0] << 8 | info[1], info[2] << 8 | info[3]
                self.rate = (info[10] << 12) | (info[11] << 4) | (info[12] >> 4)
                if min_bs == max_bs:
                    self._fixed_block = min_bs
                # The next stream starts mid-file: mark the total length and
                # the MD5 signature as unknown (zero), as live encoders do.
                b = bytearray(block)
                b[4 + 13] &= 0xF0
                b[4 + 14:4 + 18] = b"\0\0\0\0"
                b[4 + 18:4 + 34] = bytes(16)
                block = bytes(b)
            self._header += block
            buf.consume(4 + size)
            if last:
                self._meta_done = True
        while self.reason is None and self._meta_done:
            if self._cur is None:
                if len(buf) < _MAX_HEADER:
                    return
                h = parse_frame_header(buf.data[:_MAX_HEADER], self.rate)
                if h is None:
                    self.fail("FLAC frame header not found where expected")
                    return
                self._cur = h
                if not self.rate:
                    self.rate = h.rate
                self._sample = self._sample_of(h)
                self._mark(buf.base, self._sample / self.rate)
                self.ready = True
            nxt = self._find_next(buf)
            if nxt is None:
                # A damaged frame hides the next header (its CRC never matches):
                # no frame is larger than its samples stored uncompressed.
                limit = min(MAX_FRAME, _verbatim_bound(buf.data, self._cur.block))
                if len(buf) > limit:
                    self.fail("FLAC frame sync lost (no valid next frame header); stream not understood")
                return
            start, end = buf.base, buf.base + nxt
            self.frames.append((start, end))
            self.seconds = (self._sample + self._cur.block) / self.rate
            buf.consume(nxt)
            self._cur = None

    def _sample_of(self, h: FrameHeader) -> int:
        if h.variable:
            return h.number
        block = self._fixed_block or h.block
        if not self._fixed_block:
            self._fixed_block = h.block
        return h.number * block

    def _find_next(self, buf: ByteBuffer) -> int | None:
        """Offset in ``buf`` of the next valid frame header after the current one."""
        cur = self._cur
        assert cur is not None
        data = buf.data
        pos = cur.length
        while True:
            pos = data.find(b"\xff", pos)
            if pos < 0 or pos + _MAX_HEADER > len(data):
                return None
            if data[pos + 1] & 0xFE == 0xF8:
                h = parse_frame_header(data[pos:pos + _MAX_HEADER], self.rate)
                if h is not None and h.variable == cur.variable:
                    expected = cur.number + (cur.block if cur.variable else 1)
                    if h.number == expected and crc16(data[:pos - 2]) == (data[pos - 2] << 8 | data[pos - 1]):
                        return pos
            pos += 1

    def prune(self, offset: int) -> None:
        super().prune(offset)
        while self.frames and self.frames[0][0] < offset:
            self.frames.popleft()

    def header(self) -> bytes:
        return bytes(self._header)

    def forwarder(self, cut: Cut) -> Forwarder:
        return _FlacForwarder(self, cut.offset)

    def describe(self) -> str:
        return f"FLAC ({self.rate} Hz{', raw frames' if not self._header else ''})"


class _FlacForwarder(Forwarder):
    """Emits complete frames renumbered from zero."""

    def __init__(self, parser: FlacParser, start: int) -> None:
        self.parser = parser
        self.pos = start
        self.pending = bytearray()
        self.base: int | None = None
        self.prev: FrameHeader | None = None

    def push(self, data: bytes) -> bytes:
        self.pending += data
        out = bytearray()
        for start, end in list(self.parser.frames):
            if start < self.pos:
                continue
            if start != self.pos or end - self.pos > len(self.pending):
                break
            out += self._rewrite(bytes(self.pending[:end - start]))
            del self.pending[:end - start]
            self.pos = end
        return bytes(out)

    def _rewrite(self, frame: bytes) -> bytes:
        h = parse_frame_header(frame[:_MAX_HEADER], self.parser.rate)
        if h is None:
            return frame
        if self.base is None:
            self.base = h.number
        number = h.number - self.base
        head = bytearray(frame[:h.number_at]) + _encode_utf8_number(number)
        head += frame[h.number_at + h.number_len:h.length - 1]
        head.append(_crc8(head))
        body = bytearray(head) + frame[h.length:-2]
        return bytes(body) + crc16(body).to_bytes(2, "big")

    def flush(self) -> bytes:
        rest, self.pending = bytes(self.pending), bytearray()
        if not rest:
            return b""
        h = parse_frame_header(rest[:_MAX_HEADER], self.parser.rate)
        if h is None or len(rest) < h.length + 2:
            return rest
        return self._rewrite(rest)
