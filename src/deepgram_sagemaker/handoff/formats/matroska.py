"""WebM and Matroska with one audio track (Opus, Vorbis, AAC, FLAC, ...).

The next stream gets a header built from the original: the EBML header, a
Segment of unknown size (as live encoders write it), and the Info and
Tracks elements. SeekHead and Cues are left out because their byte
positions would be wrong. Then it gets the elements from a Cluster start
on. Each Cluster's Timecode is rewritten relative to the cut (same byte
width), so the new stream's timestamps start at zero. Time comes from the
cluster timecode plus each block's relative timecode.

Cuts are made at Cluster starts. Encoders start a cluster every few seconds
(at most about 32 s apart for audio, the range of a block's relative
timecode), so the pre-roll can be longer than ``handoff_preroll``. For
Vorbis, time comes from the block sizes instead (see :mod:`.vorbis`): the
number of samples a decoder has returned up to and including a cluster's
first packet, which is where a stream cut there starts returning audio.
Segments and Clusters of unknown size are supported.
"""

from __future__ import annotations

from .base import AudioParser, ByteBuffer, Cut, Forwarder
from .vorbis import VorbisBlocks, xiph_packets

EBML = 0x1A45DFA3
SEGMENT = 0x18538067
CLUSTER = 0x1F43B675
TIMECODE = 0xE7
SIMPLE_BLOCK = 0xA3
BLOCK_GROUP = 0xA0
BLOCK = 0xA1
INFO = 0x1549A966
TIMECODE_SCALE = 0x2AD7B1
TRACKS = 0x1654AE6B
TRACK_ENTRY = 0xAE
CODEC_ID = 0x86
CODEC_PRIVATE = 0x63A2
# Segment-level elements: one of these ends a Cluster of unknown size.
_SEGMENT_LEVEL = {CLUSTER, INFO, TRACKS, 0x114D9B74, 0x1C53BB6B, 0x1254C367, 0x1043A770, 0x1941A469}
UNKNOWN = -1
# Elements a Cluster can hold (Timecode, SimpleBlock, BlockGroup, Position,
# PrevSize, SilentTracks, EncryptedBlock, Void, CRC-32). Anything else means
# the parser has lost its place in the stream.
_CLUSTER_LEVEL = {TIMECODE, SIMPLE_BLOCK, BLOCK_GROUP, 0xA7, 0xAB, 0x5854, 0xAF, 0xEC, 0xBF}
# No element of a live audio stream (other than a Segment or Cluster, whose
# bodies are parsed) is this large; a larger size means lost sync.
MAX_ELEMENT = 64 << 20


def read_vint(b: bytes | bytearray, pos: int, keep_marker: bool) -> tuple[int, int] | None:
    """EBML variable-length integer at ``pos``: ``(value, length)``. Sizes
    of all ones mean unknown and return ``UNKNOWN``."""
    if pos >= len(b):
        return None
    first = b[pos]
    if first == 0:
        return None
    length = 1
    mask = 0x80
    while not first & mask:
        length += 1
        mask >>= 1
    if pos + length > len(b):
        return None
    value = first if keep_marker else first & (mask - 1)
    all_ones = (first & (mask - 1)) == mask - 1
    for i in range(1, length):
        value = (value << 8) | b[pos + i]
        all_ones = all_ones and b[pos + i] == 0xFF
    if not keep_marker and all_ones:
        return UNKNOWN, length
    return value, length


def _malformed(b: bytes | bytearray) -> bool:
    """True if the bytes at the start cannot begin an element header (as
    opposed to not being complete yet): a zero first byte, an ID longer than
    4 bytes, or a zero first byte in the size."""
    if not b:
        return False
    if b[0] == 0 or b[0] < 0x10:  # IDs are 1 to 4 bytes long
        return True
    idlen = 1
    while not b[0] & (0x80 >> (idlen - 1)):
        idlen += 1
    return len(b) > idlen and b[idlen] == 0


def element_header(b: bytes | bytearray, pos: int = 0) -> tuple[int, int, int] | None:
    """``(id, size, header length)`` of the element at ``pos``."""
    eid = read_vint(b, pos, True)
    if eid is None:
        return None
    size = read_vint(b, pos + eid[1], False)
    if size is None:
        return None
    return eid[0], size[0], eid[1] + size[1]


def _children(b: bytes) -> list[tuple[int, bytes]]:
    out = []
    pos = 0
    while pos < len(b):
        h = element_header(b, pos)
        if h is None or h[1] == UNKNOWN:
            break
        eid, size, hl = h
        out.append((eid, b[pos + hl:pos + hl + size]))
        pos += hl + size
    return out


DURATION = 0x4489


def _without_duration(element: bytes, hl: int) -> bytes:
    """The Info element without Duration: the next stream starts mid-file and
    its length is unknown, as with a live encoder."""
    body = bytearray()
    pos = hl
    while pos < len(element):
        h = element_header(element, pos)
        if h is None or h[1] == UNKNOWN:
            return element
        cid, size, chl = h
        if cid != DURATION:
            body += element[pos:pos + chl + size]
        pos += chl + size
    eid = read_vint(element, 0, True)
    assert eid is not None
    return element[:eid[1]] + _size_vint(len(body)) + bytes(body)


def _size_vint(n: int) -> bytes:
    for length in range(1, 9):
        if n < (1 << (7 * length)) - 1:
            return ((1 << (7 * length)) | n).to_bytes(length, "big")
    raise ValueError("element too large")


class MatroskaParser(AudioParser):
    name = "webm"

    def __init__(self) -> None:
        super().__init__()
        self._buf = ByteBuffer()
        self._header = bytearray()
        self._level = "top"
        self._skip = 0
        self._cluster_end: int | None = None  # absolute end of a known-size cluster
        self._cluster_tc = 0
        self.scale = 1_000_000  # nanoseconds per timecode unit
        self.codec = ""
        self.has_info = False
        self.has_tracks = False
        # Cluster timecode values: absolute offset of the value -> (width, value).
        self.timecodes: dict[int, tuple[int, int]] = {}
        self._cluster_time: dict[int, int] = {}  # cluster start offset -> timecode
        self._pending_cluster: int | None = None
        self._private = b""
        self.vorbis: VorbisBlocks | None = None
        self._last_block: int | None = None  # Vorbis block size of the last block
        self._unmarked: tuple[int, float] | None = None  # Vorbis cluster awaiting its first block
        self._samples = 0  # Vorbis samples a decoder has returned so far

    @property
    def parsed(self) -> int:
        """Bytes before this offset are fully parsed."""
        return self._buf.base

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
            if self._level == "cluster" and self._cluster_end is not None and buf.base >= self._cluster_end:
                self._level = "segment"
            h = element_header(buf.data)
            if h is None:
                if _malformed(buf.data):
                    self.fail("Matroska element sync lost (invalid element header)")
                return
            eid, size, hl = h
            if eid > 0xFFFFFFFF:
                self.fail("Matroska element sync lost (element ID longer than 4 bytes)")
                continue
            if eid not in (SEGMENT, CLUSTER) and size != UNKNOWN and size > MAX_ELEMENT:
                self.fail("Matroska element sync lost (implausible element size)")
                continue
            if self._level == "top":
                if eid == EBML and size != UNKNOWN:
                    if len(buf) < hl + size:
                        return
                    self._header += buf.data[:hl + size]
                    buf.consume(hl + size)
                elif eid == SEGMENT:
                    self._header += buf.data[:4] + b"\x01\xff\xff\xff\xff\xff\xff\xff"
                    buf.consume(hl)
                    self._level = "segment"
                else:
                    self.fail("WebM/Matroska stream does not start with an EBML header and Segment")
                continue
            if self._level == "cluster" and self._cluster_end is None and eid in _SEGMENT_LEVEL:
                self._level = "segment"
            if self._level == "segment":
                if eid in (INFO, TRACKS):
                    if size == UNKNOWN:
                        self.fail("Matroska Info/Tracks of unknown size")
                        continue
                    if len(buf) < hl + size:
                        return
                    element = bytes(buf.data[:hl + size])
                    self._segment_child(eid, element[hl:])
                    self._header += _without_duration(element, hl) if eid == INFO else element
                    buf.consume(hl + size)
                elif eid == CLUSTER:
                    if not (self.has_info and self.has_tracks):
                        self.fail("Matroska Cluster before Info and Tracks")
                        continue
                    start = buf.base
                    self._cluster_end = None if size == UNKNOWN else start + hl + size
                    self._pending_cluster = start
                    self._level = "cluster"
                    self.ready = True
                    buf.consume(hl)
                elif size == UNKNOWN:
                    self.fail("Matroska element of unknown size at segment level")
                else:
                    self._skip = hl + size
                continue
            # cluster level
            if eid not in _CLUSTER_LEVEL:
                self.fail(f"Matroska element sync lost (unexpected element 0x{eid:X} in a Cluster)")
                continue
            if eid == TIMECODE:
                if size == UNKNOWN or len(buf) < hl + size:
                    if size == UNKNOWN:
                        self.fail("bad Matroska cluster timecode")
                    return
                value = int.from_bytes(buf.data[hl:hl + size], "big")
                self._cluster_tc = value
                self.timecodes[buf.base + hl] = (size, value)
                if self._pending_cluster is not None:
                    t = value * self.scale / 1e9
                    self._cluster_time[self._pending_cluster] = value
                    if self.vorbis is None:
                        self._mark(self._pending_cluster, t, t)
                    else:
                        self._unmarked = (self._pending_cluster, t)
                    self._pending_cluster = None
                buf.consume(hl + size)
            elif eid in (SIMPLE_BLOCK, BLOCK_GROUP):
                if size == UNKNOWN:
                    self.fail("Matroska block of unknown size")
                    continue
                need = hl + size if self.vorbis is not None else hl + 16 if eid == BLOCK_GROUP else hl + 4
                if len(buf) < min(need, hl + size):
                    return
                rel = self._block_time(buf.data, hl, eid)
                if rel is not None:
                    self.seconds = max(self.seconds, (self._cluster_tc + rel) * self.scale / 1e9)
                if self.vorbis is not None:
                    self._vorbis_block(buf.data, hl, eid)
                self._skip = hl + size
            elif size == UNKNOWN:
                self.fail("Matroska element of unknown size inside a Cluster")
            else:
                self._skip = hl + size

    def _block_start(self, data: bytes | bytearray, hl: int, eid: int) -> tuple[int, int] | None:
        """``(offset of the block's track number, its length)``."""
        pos = hl
        if eid == BLOCK_GROUP:
            inner = element_header(data, pos)
            if inner is None or inner[0] != BLOCK:
                return None
            pos += inner[2]
        track = read_vint(data, pos, False)
        if track is None:
            return None
        return pos, track[1]

    def _block_time(self, data: bytes | bytearray, hl: int, eid: int) -> int | None:
        start = self._block_start(data, hl, eid)
        if start is None or start[0] + start[1] + 2 > len(data):
            return None
        pos = start[0] + start[1]
        return int.from_bytes(data[pos:pos + 2], "big", signed=True)

    def _vorbis_block(self, data: bytes | bytearray, hl: int, eid: int) -> None:
        """Counts the samples a decoder returns for each frame (see
        :mod:`.vorbis`); a cluster is marked at the count after its first
        frame, which is where a stream cut there starts returning audio."""
        assert self.vorbis is not None
        frames = self._frames(data, hl, eid)
        if frames is None:
            self.fail("cannot read a Matroska Vorbis block")
            return
        for i, first in enumerate(frames):
            cur = self.vorbis.blocksize(first) if first is not None else None
            if cur is None:
                self.fail("unreadable Vorbis packet in Matroska")
                return
            self._samples += self.vorbis.skipped(self._last_block, cur)
            self._last_block = cur
            if i == 0 and self._unmarked is not None:
                offset, _ = self._unmarked
                self._unmarked = None
                t = self._samples / self.vorbis.rate
                self._mark(offset, t, t)

    def _frames(self, data: bytes | bytearray, hl: int, eid: int) -> list[int | None] | None:
        """First byte of each frame in a whole block (any lacing)."""
        start = self._block_start(data, hl, eid)
        if start is None:
            return None
        pos = start[0] + start[1] + 2
        end = len(data)
        if eid == BLOCK_GROUP:
            inner = element_header(data, hl)
            if inner is None:
                return None
            end = hl + inner[2] + inner[1]
        if pos >= end:
            return None
        lacing = (data[pos] >> 1) & 3
        pos += 1
        if lacing == 0:
            return [data[pos] if pos < end else None]
        if pos >= end:
            return None
        n = data[pos] + 1
        pos += 1
        sizes: list[int] = []
        if lacing == 1:  # Xiph
            for _ in range(n - 1):
                size = 0
                while True:
                    if pos >= end:
                        return None
                    b = data[pos]
                    pos += 1
                    size += b
                    if b != 255:
                        break
                sizes.append(size)
        elif lacing == 3:  # EBML
            first = read_vint(data, pos, False)
            if first is None:
                return None
            sizes.append(first[0])
            pos += first[1]
            for _ in range(n - 2):
                v = read_vint(data, pos, False)
                if v is None:
                    return None
                bias = (1 << (7 * v[1] - 1)) - 1
                sizes.append(sizes[-1] + v[0] - bias)
                pos += v[1]
        else:  # fixed
            each = (end - pos) // n
            sizes = [each] * (n - 1)
        out: list[int | None] = []
        for size in [*sizes, end - pos - sum(sizes)]:
            out.append(data[pos] if size > 0 and pos < end else None)
            pos += size
        return out

    def _segment_child(self, eid: int, body: bytes) -> None:
        if eid == INFO:
            self.has_info = True
            for cid, value in _children(body):
                if cid == TIMECODE_SCALE:
                    self.scale = int.from_bytes(value, "big") or 1_000_000
        else:
            self.has_tracks = True
            entries = [v for cid, v in _children(body) if cid == TRACK_ENTRY]
            if len(entries) != 1:
                self.fail(f"Matroska with {len(entries)} tracks; only one audio track is supported")
                return
            for cid, value in _children(entries[0]):
                if cid == CODEC_ID:
                    self.codec = value.decode("ascii", "replace")
                elif cid == CODEC_PRIVATE:
                    self._private = value
            if self.codec == "A_VORBIS":
                try:
                    packets = xiph_packets(self._private)
                    self.vorbis = VorbisBlocks(packets[0], packets[2])
                except (ValueError, IndexError) as exc:
                    self.fail(f"cannot read the Vorbis headers: {exc}")

    def prune(self, offset: int) -> None:
        super().prune(offset)
        for d in (self.timecodes, self._cluster_time):
            for k in [k for k in d if k < offset]:
                del d[k]

    def header(self) -> bytes:
        return bytes(self._header)

    def forwarder(self, cut: Cut) -> Forwarder:
        return _MatroskaForwarder(self, cut.offset, self._cluster_time.get(cut.offset, 0))

    def describe(self) -> str:
        return f"WebM/Matroska ({self.codec or 'unknown codec'})"


class _MatroskaForwarder(Forwarder):
    """Rewrites cluster timecodes relative to the cut, in place."""

    def __init__(self, parser: MatroskaParser, start: int, base_tc: int) -> None:
        self.parser = parser
        self.pos = start
        self.base = base_tc
        self.pending = bytearray()

    def push(self, data: bytes) -> bytes:
        self.pending += data
        safe = min(self.parser.parsed, self.pos + len(self.pending))
        n = safe - self.pos
        if n <= 0:
            return b""
        out = bytearray(self.pending[:n])
        del self.pending[:n]
        for offset, (width, value) in self.parser.timecodes.items():
            if self.pos <= offset and offset + width <= self.pos + n:
                rel = offset - self.pos
                out[rel:rel + width] = max(0, value - self.base).to_bytes(width, "big")
        self.pos += n
        return bytes(out)

    def flush(self) -> bytes:
        rest, self.pending = bytes(self.pending), bytearray()
        return rest
