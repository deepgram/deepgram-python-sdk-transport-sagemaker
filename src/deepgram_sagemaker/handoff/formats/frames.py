"""Self-delimiting frame streams: MP3 (MPEG audio), AAC in ADTS, and AMR.

Every frame starts with a header that gives its length and duration, and a
decoder can start at any frame. Each frame start is a cut point; the next
stream needs no header. An ID3v2 tag at the start of MP3 or ADTS audio is
skipped (the next stream does not need it).

MP3's bit reservoir means the first frame or two a new stream decodes may
be incomplete; the pre-roll covers that.
"""

from __future__ import annotations

from .base import AudioParser, ByteBuffer

# Give up when this many bytes in a row do not parse as frames.
MAX_RESYNC = 64 * 1024


class SyncFrameParser(AudioParser):
    """Walks frames with :meth:`_frame`. When ``check_next`` is set, a frame
    counts only once the next frame's header is also valid (or the frame is
    the last one seen), which rejects false sync words."""

    check_next = True
    skip_id3 = True

    def __init__(self) -> None:
        super().__init__()
        self._buf = ByteBuffer()
        self._started = False
        self._samples = 0.0  # audio time in seconds, as a float sum
        self._lost = 0
        self.rate = 0

    def _frame(self, b: bytes) -> tuple[int, float] | None:
        """``(length, seconds)`` of the frame whose header starts ``b``, or
        ``None`` if ``b`` does not start a valid frame header."""
        raise NotImplementedError

    header_bytes = 4  # bytes needed to read a frame header

    def _is_metadata_frame(self, frame: bytes) -> bool:
        return False

    def _start(self, buf: ByteBuffer) -> bool:
        """Handle a prefix (tag or magic). Returns False to wait for bytes."""
        if self.skip_id3:
            if len(buf) < 10:
                return b"ID3"[: len(buf)] != bytes(buf.data[:3])  # not a tag: go on
            if buf.data[:3] == b"ID3":
                size = ((buf.data[6] & 0x7F) << 21 | (buf.data[7] & 0x7F) << 14
                        | (buf.data[8] & 0x7F) << 7 | (buf.data[9] & 0x7F)) + 10
                if buf.data[5] & 0x10:
                    size += 10
                self._skip = size
        return True

    _skip = 0

    def feed(self, data: bytes) -> None:
        self.end += len(data)
        buf = self._buf
        buf.append(data)
        while self.reason is None:
            if self._skip:
                n = min(self._skip, len(buf))
                buf.consume(n)
                self._skip -= n
                if self._skip:
                    return
            if not self._started:
                if not self._start(buf):
                    return
                self._started = True
                continue
            if len(buf) < self.header_bytes:
                return
            head = self._frame(bytes(buf.data[: self.header_bytes]))
            if head is None:
                self._resync(buf)
                continue
            length, seconds = head
            need = length + (self.header_bytes if self.check_next else 0)
            if len(buf) < need:
                return
            if self.check_next and self._frame(bytes(buf.data[length:length + self.header_bytes])) is None:
                self._resync(buf)
                continue
            frame = bytes(buf.data[:length])
            if not self._is_metadata_frame(frame):
                self._mark(buf.base, self._samples)
                self._samples += seconds
                self.seconds = self._samples
                self.ready = True
            self._lost = 0
            buf.consume(length)

    def _resync(self, buf: ByteBuffer) -> None:
        buf.consume(1)
        self._lost += 1
        if self._lost > MAX_RESYNC:
            self.fail(f"no {self.name} frame found in {MAX_RESYNC} bytes")


_MP3_BITRATES = {
    # (version is MPEG-1, layer) -> kbit/s by index
    (True, 1): [0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448],
    (True, 2): [0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384],
    (True, 3): [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320],
    (False, 1): [0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256],
    (False, 2): [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
    (False, 3): [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
}
_MP3_RATES = {3: [44100, 48000, 32000], 2: [22050, 24000, 16000], 0: [11025, 12000, 8000]}


def mp3_header(b: bytes) -> tuple[int, int, int, bool, bool] | None:
    """``(length, samples, rate, mpeg1, mono)`` of an MPEG audio frame header."""
    if len(b) < 4 or b[0] != 0xFF or (b[1] & 0xE0) != 0xE0:
        return None
    version = (b[1] >> 3) & 3  # 3 = MPEG-1, 2 = MPEG-2, 0 = MPEG-2.5
    layer = 4 - ((b[1] >> 1) & 3)  # 1..3; 4 means reserved
    br_index, sr_index = b[2] >> 4, (b[2] >> 2) & 3
    if version == 1 or layer == 4 or br_index in (0, 15) or sr_index == 3:
        return None  # reserved values, or free format (no frame length)
    mpeg1 = version == 3
    bitrate = _MP3_BITRATES[(mpeg1, layer)][br_index] * 1000
    rate = _MP3_RATES[version][sr_index]
    padding = (b[2] >> 1) & 1
    if layer == 1:
        length, samples = (12 * bitrate // rate + padding) * 4, 384
    elif layer == 2 or mpeg1:
        length, samples = 144 * bitrate // rate + padding, 1152
    else:
        length, samples = 72 * bitrate // rate + padding, 576
    mono = (b[3] >> 6) == 3
    return length, samples, rate, mpeg1, mono


class Mp3Parser(SyncFrameParser):
    name = "mp3"

    def _frame(self, b: bytes) -> tuple[int, float] | None:
        h = mp3_header(b)
        if h is None:
            return None
        length, samples, rate, _, _ = h
        self.rate = rate
        return length, samples / rate

    def _is_metadata_frame(self, frame: bytes) -> bool:
        # A Xing/Info or VBRI frame at the start carries no audio.
        if self.ready:
            return False
        h = mp3_header(frame)
        if h is None:
            return False
        _, _, _, mpeg1, mono = h
        side = (17 if mono else 32) if mpeg1 else (9 if mono else 17)
        return frame[4 + side:8 + side] in (b"Xing", b"Info") or frame[36:40] == b"VBRI"

    def describe(self) -> str:
        return f"MP3 ({self.rate} Hz)"


_ADTS_RATES = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350]


class AdtsParser(SyncFrameParser):
    """AAC in ADTS frames (1024 samples per raw data block)."""

    name = "aac"
    header_bytes = 7

    def _frame(self, b: bytes) -> tuple[int, float] | None:
        if len(b) < 7 or b[0] != 0xFF or (b[1] & 0xF6) != 0xF0:
            return None
        sr_index = (b[2] >> 2) & 0xF
        if sr_index >= len(_ADTS_RATES):
            return None
        length = ((b[3] & 3) << 11) | (b[4] << 3) | (b[5] >> 5)
        if length < 7:
            return None
        blocks = (b[6] & 3) + 1
        self.rate = _ADTS_RATES[sr_index]
        return length, 1024 * blocks / self.rate

    def describe(self) -> str:
        return f"AAC/ADTS ({self.rate} Hz)"


# AMR frame sizes in bytes after the one-byte table of contents, by frame type.
_AMR_NB = [12, 13, 15, 17, 19, 20, 26, 31, 5, 6, 5, 5, 0, 0, 0, 0]
_AMR_WB = [17, 23, 32, 36, 40, 46, 50, 58, 60, 5, 0, 0, 0, 0, 0, 0]
_AMR_NB_VALID = set(range(0, 12)) | {15}
_AMR_WB_VALID = set(range(0, 10)) | {14, 15}


class AmrParser(SyncFrameParser):
    """AMR-NB or AMR-WB frames of 20 ms, in the storage format ("#!AMR\\n"
    magic, replayed to the next stream) or raw (``encoding=amr-nb|amr-wb``)."""

    check_next = False
    skip_id3 = False
    header_bytes = 1

    def __init__(self, wideband: bool | None) -> None:
        super().__init__()
        self.wideband = wideband
        self._magic = b""
        self.name = "amr"

    def _start(self, buf: ByteBuffer) -> bool:
        if len(buf) < 9 and (b"#!AMR"[: len(buf)] == bytes(buf.data[:5])):
            return False
        if buf.data[:9] == b"#!AMR-WB\n":
            self._magic, self.wideband = b"#!AMR-WB\n", True
        elif buf.data[:6] == b"#!AMR\n":
            self._magic, self.wideband = b"#!AMR\n", False
        elif buf.data[:5] == b"#!AMR":
            self.fail("multichannel AMR is not supported for handoff")
            return False
        if self.wideband is None:
            self.fail("AMR audio without a storage header needs encoding=amr-nb or amr-wb")
            return False
        self._skip = len(self._magic)
        return True

    def _frame(self, b: bytes) -> tuple[int, float] | None:
        toc = b[0]
        ft = (toc >> 3) & 0xF
        valid = _AMR_WB_VALID if self.wideband else _AMR_NB_VALID
        if toc & 0x83 or ft not in valid:
            return None
        sizes = _AMR_WB if self.wideband else _AMR_NB
        return 1 + sizes[ft], 0.020

    def _resync(self, buf: ByteBuffer) -> None:
        self.fail("invalid AMR frame header; AMR has no sync word to recover from")

    def header(self) -> bytes:
        return self._magic

    def describe(self) -> str:
        return f"AMR-{'WB' if self.wideband else 'NB'}{' (storage format)' if self._magic else ''}"
