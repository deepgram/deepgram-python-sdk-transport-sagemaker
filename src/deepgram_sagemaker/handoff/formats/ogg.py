"""Ogg: Opus, Vorbis, FLAC and Speex in one logical stream.

The header packets (for Opus: OpusHead and OpusTags) sit on their own pages
at the start. The next stream gets those header pages, then whole pages
from a page boundary on. The pages it gets are renumbered so the sequence
continues from the headers without a gap, and their granule positions are
made relative to the cut, so the new stream looks like a file that starts
there. Time comes from granule positions (48 kHz for Opus, less pre-skip).
For Vorbis, any packet can start the new stream (its first page is
rewritten to begin with that packet), so a cut on the engine's 10 ms grid is
always near, and time is counted from block sizes, including the audio a
decoder does not return for the first packet it gets (see :mod:`.vorbis`).

Chained or multiplexed Ogg (more than one logical stream) is not supported.
"""

from __future__ import annotations

import struct

from .base import AudioParser, ByteBuffer, Cut, Forwarder
from .vorbis import VorbisBlocks

_NO_GRANULE = 0xFFFFFFFFFFFFFFFF


def _crc_table() -> list[int]:
    table = []
    for i in range(256):
        r = i << 24
        for _ in range(8):
            r = ((r << 1) ^ 0x04C11DB7) if r & 0x80000000 else (r << 1)
        table.append(r & 0xFFFFFFFF)
    return table


_CRC = _crc_table()


def ogg_crc(page: bytes | bytearray) -> int:
    crc = 0
    for byte in page:
        crc = ((crc << 8) & 0xFFFFFFFF) ^ _CRC[((crc >> 24) & 0xFF) ^ byte]
    return crc


def page_length(b: bytes | bytearray) -> int | None:
    """Length of the page at the start of ``b``, or None if more bytes are needed."""
    if len(b) < 27:
        return None
    n = b[26]
    if len(b) < 27 + n:
        return None
    return 27 + n + sum(b[27:27 + n])


def rewrite_page(page: bytes, seq: int, granule: int | None) -> bytes:
    p = bytearray(page)
    if granule is not None:
        struct.pack_into("<q", p, 6, granule)
    struct.pack_into("<I", p, 18, seq)
    struct.pack_into("<I", p, 22, 0)
    struct.pack_into("<I", p, 22, ogg_crc(p))
    return bytes(p)


def _codec(packet: bytes) -> tuple[str, int, int, int] | None:
    """``(name, rate, header packets, pre-skip)`` from the first packet."""
    if packet.startswith(b"OpusHead") and len(packet) >= 19:
        return "Opus", 48000, 2, struct.unpack_from("<H", packet, 10)[0]
    if packet.startswith(b"\x01vorbis") and len(packet) >= 16:
        return "Vorbis", struct.unpack_from("<I", packet, 12)[0], 3, 0
    if packet.startswith(b"\x7fFLAC") and len(packet) >= 30:
        headers = 1 + struct.unpack_from(">H", packet, 7)[0]
        info = packet[17:]  # after "fLaC" and the STREAMINFO block header
        rate = (info[10] << 12) | (info[11] << 4) | (info[12] >> 4)
        return "FLAC", rate, headers, 0
    if packet.startswith(b"Speex   ") and len(packet) >= 72:
        rate = struct.unpack_from("<I", packet, 36)[0]
        extra = struct.unpack_from("<I", packet, 68)[0]
        return "Speex", rate, 2 + extra, 0
    return None


class OggParser(AudioParser):
    name = "ogg"

    def __init__(self) -> None:
        super().__init__()
        self._buf = ByteBuffer()
        self._header = bytearray()
        self._header_pages = 0
        self._packets = 0
        self._codec: tuple[str, int, int, int] | None = None
        self._serial: int | None = None
        self._granule = 0  # granule position at the end of the last page
        # (page offset, granule at the cut) -> (packets of that page to drop,
        # granule position the new stream's first returned sample has).
        self._cut_points: dict[tuple[int, int], tuple[int, int]] = {}
        self._samples: int | None = None  # Vorbis: samples a decoder has returned so far
        self._header_packets: list[bytes] = []
        self._partial = b""
        self._vorbis: VorbisBlocks | None = None
        self._last_block: int | None = None  # Vorbis block size of the last packet

    def feed(self, data: bytes) -> None:
        self.end += len(data)
        buf = self._buf
        buf.append(data)
        while self.reason is None:
            if len(buf) >= 4 and buf.data[:4] != b"OggS":
                self.fail("Ogg page sync lost (no OggS capture pattern)")
                return
            length = page_length(buf.data)
            if length is None or len(buf) < length:
                return
            self._page(bytes(buf.data[:length]), buf.base)
            buf.consume(length)

    def _page(self, page: bytes, offset: int) -> None:
        flags = page[5]
        (granule,) = struct.unpack_from("<Q", page, 6)
        (serial,) = struct.unpack_from("<I", page, 14)
        nseg = page[26]
        lacing = page[27:27 + nseg]
        if self._codec is None:
            if not flags & 0x02:
                self.fail("Ogg stream does not start with a beginning-of-stream page")
                return
            first = page[27 + nseg:27 + nseg + sum(lacing)]
            self._codec = _codec(first)
            if self._codec is None:
                self.fail("unsupported codec in Ogg (supported: Opus, Vorbis, FLAC, Speex)")
                return
            self._serial = serial
        if serial != self._serial:
            self.fail("chained or multiplexed Ogg streams are not supported")
            return
        name, rate, n_headers, preskip = self._codec
        if not self.ready:
            self._header += page
            self._header_pages += 1
            self._packets += sum(1 for v in lacing if v < 255)
            self._collect_headers(page, lacing)
            if self._packets >= n_headers:
                if self._packets > n_headers or (lacing and lacing[-1] == 255):
                    self.fail(f"Ogg {name} audio shares a page with the headers")
                    return
                if name == "Vorbis":
                    try:
                        self._vorbis = VorbisBlocks(self._header_packets[0], self._header_packets[2])
                    except (ValueError, IndexError) as exc:
                        self.fail(f"cannot read the Vorbis headers: {exc}")
                        return
                self.ready = True
            return
        starts = self._packet_starts(page, lacing, flags)
        if self._vorbis is not None:
            # Every packet that starts on the page is a cut point: the page
            # is rewritten to begin with it (see _OggForwarder). Time is the
            # count of samples a decoder returns up to and including it.
            if self._samples is None:
                self._samples = self._granule
            for j, i in enumerate(starts):
                cur = self._vorbis.blocksize(page[i])
                self._samples += self._vorbis.skipped(self._last_block, cur)
                self._last_block = cur
                self._cut_points[(offset, self._samples)] = (j, self._samples)
                self._mark(offset, self._samples / rate, self._samples / rate)
        elif not flags & 0x01:  # the page starts a new packet: a cut point
            base = self._granule
            self._cut_points[(offset, base)] = (0, base)
            self._mark(offset, max(0.0, (base - preskip) / rate), base / rate)
        if granule != _NO_GRANULE:
            self._granule = granule
            self.seconds = max(0.0, (granule - preskip) / rate)

    def _collect_headers(self, page: bytes, lacing: bytes) -> None:
        pos = 27 + len(lacing)
        for v in lacing:
            self._partial += page[pos:pos + v]
            pos += v
            if v < 255:
                self._header_packets.append(self._partial)
                self._partial = b""

    @staticmethod
    def _packet_starts(page: bytes, lacing: bytes, flags: int) -> list[int]:
        """Offsets in ``page`` of the first byte of each packet that starts on it."""
        out = []
        pos = 27 + len(lacing)
        starting = not flags & 0x01
        for v in lacing:
            if starting and v:
                out.append(pos)
            starting = v < 255
            pos += v
        return out

    def prune(self, offset: int) -> None:
        super().prune(offset)
        for k in [k for k in self._cut_points if k[0] < offset]:
            del self._cut_points[k]

    def header(self) -> bytes:
        return bytes(self._header)

    def forwarder(self, cut: Cut) -> Forwarder:
        assert self._codec is not None
        rate = self._codec[1]
        key = (cut.offset, round(cut.shift * rate))
        drop, base = self._cut_points.get(key, (0, round(cut.shift * rate)))
        return _OggForwarder(self._header_pages, base, drop)

    def describe(self) -> str:
        if self._codec is None:
            return "Ogg"
        name, rate, _, preskip = self._codec
        return f"Ogg {name} ({rate} Hz" + (f", pre-skip {preskip})" if preskip else ")")


def _from_packet(page: bytes, index: int) -> bytes:
    """The page from the ``index``-th packet that starts on it, as a page
    that starts with a fresh packet."""
    nseg = page[26]
    lacing = page[27:27 + nseg]
    starting = not page[5] & 0x01
    count = -1
    keep_from = None
    pos = 27 + nseg
    body_from = pos
    for n, v in enumerate(lacing):
        if starting and v:
            count += 1
            if count == index:
                keep_from, body_from = n, pos
                break
        starting = v < 255
        pos += v
    if keep_from is None or (keep_from == 0 and not page[5] & 0x01):
        return page
    new_lacing = lacing[keep_from:]
    head = bytearray(page[:27])
    head[5] &= ~0x03 & 0xFF  # no continuation, not beginning of stream
    head[26] = len(new_lacing)
    return bytes(head) + bytes(new_lacing) + page[body_from:]


class _OggForwarder(Forwarder):
    """Renumbers pages after the header pages and makes granule positions
    relative to the cut."""

    def __init__(self, first_seq: int, base_granule: int, drop_packets: int = 0) -> None:
        self.seq = first_seq
        self.base = base_granule
        self.drop = drop_packets  # packets to drop from the first page
        self.first = True
        self.pending = bytearray()

    def push(self, data: bytes) -> bytes:
        self.pending += data
        out = bytearray()
        while True:
            length = page_length(self.pending)
            if length is None or len(self.pending) < length:
                break
            page = bytes(self.pending[:length])
            del self.pending[:length]
            if self.first:
                self.first = False
                page = _from_packet(page, self.drop)
            (granule,) = struct.unpack_from("<Q", page, 6)
            new_granule = None if granule == _NO_GRANULE else max(0, granule - self.base)
            out += rewrite_page(page, self.seq, new_granule)
            self.seq += 1
        return bytes(out)

    def flush(self) -> bytes:
        rest, self.pending = bytes(self.pending), bytearray()
        return rest
