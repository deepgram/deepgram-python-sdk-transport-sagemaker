"""Vorbis block sizes, for timing a stream that starts mid-file.

A Vorbis decoder returns no audio for the first packet it gets: that packet
only primes the overlap with the next one. A new stream cut at packet ``k``
therefore starts ``prev/4 + cur/4`` samples later than the cut's granule
position, where ``prev`` and ``cur`` are the block sizes of packets ``k-1``
and ``k``. Block sizes come from the identification header and from each
packet's mode number, which indexes the mode list at the end of the setup
header.
"""

from __future__ import annotations


class VorbisBlocks:
    """Block size of each packet, from the identification and setup headers."""

    def __init__(self, ident: bytes, setup: bytes) -> None:
        if len(ident) < 30 or not ident.startswith(b"\x01vorbis") or not setup.startswith(b"\x05vorbis"):
            raise ValueError("not Vorbis identification and setup headers")
        self.rate = int.from_bytes(ident[12:16], "little")
        self.sizes = (1 << (ident[28] & 0x0F), 1 << (ident[28] >> 4))
        self.flags = _mode_blockflags(setup)
        self.mode_bits = (len(self.flags) - 1).bit_length()

    def blocksize(self, first_byte: int) -> int | None:
        """Block size of the audio packet whose first byte is ``first_byte``
        (the mode number fits in it: at most 6 bits after the type bit)."""
        if first_byte & 1:
            return None  # not an audio packet
        mode = (first_byte >> 1) & ((1 << self.mode_bits) - 1)
        if mode >= len(self.flags):
            return None
        return self.sizes[self.flags[mode]]

    def skipped(self, prev: int | None, cur: int | None) -> int:
        """Samples a decoder started at a packet of size ``cur`` does not
        return, compared with one that also decoded the previous packet of
        size ``prev``. Zero at the start of the session (no previous packet:
        both decoders skip the same packet)."""
        if prev is None or cur is None:
            return 0
        return prev // 4 + cur // 4


def _mode_blockflags(setup: bytes) -> list[int]:
    """Block flag of each mode. The modes close the setup header and are read
    backwards from its framing bit, as the setup header cannot be read
    forwards without decoding every codebook. Each mode is a block flag (1
    bit), window type and transform type (16 bits each, always 0) and a
    mapping number (8 bits), preceded by the mode count less one (6 bits)."""

    def bit(i: int) -> int:
        return (setup[i >> 3] >> (i & 7)) & 1

    def value(start: int, n: int) -> int:
        return sum(bit(start + j) << j for j in range(n))

    p = len(setup) * 8 - 1
    while p >= 0 and not bit(p):
        p -= 1
    end = p  # framing bit; the last mode ends just before it
    found = 0
    count = 0
    lowest = 7 * 8  # after the packet type and "vorbis"
    while True:
        start = end - 41 * (count + 1)  # forward start of the earliest mode so far
        if start - 6 < lowest:
            break
        if value(start + 33, 8) > 63 or value(start + 1, 16) or value(start + 17, 16):
            break
        count += 1
        if value(start - 6, 6) + 1 == count:
            found = count
        if count >= 64:
            break
    if not found:
        raise ValueError("cannot find the Vorbis mode list")
    first = end - 41 * found
    return [bit(first + 41 * i) for i in range(found)]


def xiph_packets(private: bytes) -> list[bytes]:
    """The header packets in Matroska's Vorbis CodecPrivate (Xiph lacing)."""
    if not private:
        raise ValueError("empty CodecPrivate")
    n = private[0] + 1
    pos = 1
    sizes = []
    for _ in range(n - 1):
        size = 0
        while True:
            if pos >= len(private):
                raise ValueError("truncated CodecPrivate")
            b = private[pos]
            pos += 1
            size += b
            if b != 255:
                break
        sizes.append(size)
    out = []
    for size in sizes:
        out.append(private[pos:pos + size])
        pos += size
    out.append(private[pos:])
    return out
