"""Audio parsers for compressed and containerized audio.

Fixtures are encoded at test time with ffmpeg (skipped when it is missing).
Each test cuts the stream the way the handoff does (header + bytes from a
cut point through the forwarder) and checks that ffmpeg decodes the result
cleanly to the expected length.
"""

from __future__ import annotations

import asyncio
import random
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Any

import pytest

from deepgram_sagemaker import SageMakerConfig
from deepgram_sagemaker.handoff import HandoffTransport
from deepgram_sagemaker.handoff.formats import (
    AmrParser,
    DetectingParser,
    G729Parser,
    RawOpusParser,
    parser_for,
)
from deepgram_sagemaker.handoff.formats.base import GRID_SLACK, on_frame_grid
from deepgram_sagemaker.handoff.formats.ogg import ogg_crc, page_length

from .fakes import FakeClock

FFMPEG = shutil.which("ffmpeg")
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not installed")

ENCODINGS = {
    "mp3": ["-c:a", "libmp3lame", "-b:a", "32k", "-f", "mp3"],
    "aac": ["-c:a", "aac", "-b:a", "32k", "-f", "adts"],
    "ogg-opus": ["-c:a", "libopus", "-b:a", "24k", "-f", "ogg"],
    "ogg-vorbis": ["-c:a", "libvorbis", "-f", "ogg"],
    "ogg-flac": ["-c:a", "flac", "-f", "ogg"],
    "ogg-speex": ["-c:a", "libspeex", "-f", "ogg"],
    "flac": ["-c:a", "flac", "-f", "flac"],
    "webm-opus": ["-c:a", "libopus", "-b:a", "24k", "-f", "webm"],
    "mka-vorbis": ["-c:a", "libvorbis", "-f", "matroska"],
}
DURATION = 12.0
# Fixtures with cut points on the engine's 10 ms frame grid near 6 s. The
# others (Speex pages, WebM clusters every ~5 s) fall back to any cut point.
ON_GRID = {"mp3", "aac", "ogg-opus", "ogg-vorbis", "ogg-flac", "flac"}


@pytest.fixture(scope="module")
def fixtures(tmp_path_factory: pytest.TempPathFactory) -> dict[str, bytes]:
    if FFMPEG is None:
        pytest.skip("ffmpeg not installed")
    d = tmp_path_factory.mktemp("audio")
    src = d / "src.wav"
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"sine=frequency=440:duration={DURATION},aformat=sample_rates=16000:channel_layouts=mono",
                    str(src)], check=True)
    out = {}
    for name, args in ENCODINGS.items():
        dst = d / f"out.{name}"
        r = subprocess.run([FFMPEG, "-v", "error", "-y", "-i", str(src), *args, str(dst)], capture_output=True)
        if r.returncode == 0:
            out[name] = dst.read_bytes()
    return out


def _decode(data: bytes, tmp: Path) -> tuple[float, str]:
    path = tmp / "cut.bin"
    path.write_bytes(data)
    r = subprocess.run([FFMPEG, "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", "16000", "-"],
                       capture_output=True)
    return len(r.stdout) / 32000, r.stderr.decode(errors="replace")


def _feed(parser: Any, data: bytes, seed: int = 1) -> None:
    rnd = random.Random(seed)
    i = 0
    while i < len(data):
        n = rnd.randint(1, 3000)
        parser.feed(data[i:i + n])
        i += n


@needs_ffmpeg
@pytest.mark.parametrize("name", list(ENCODINGS))
def test_parser_tracks_time_and_cut_decodes(name: str, fixtures: dict[str, bytes], tmp_path: Path) -> None:
    if name not in fixtures:
        pytest.skip(f"ffmpeg cannot encode {name}")
    data = fixtures[name]
    p = DetectingParser()
    _feed(p, data)
    assert p.reason is None and p.ready
    assert p.seconds == pytest.approx(DURATION, abs=0.15)
    cut = p.cut(0, 6.0)
    assert cut is not None and 0 < cut.time <= 6.0 + GRID_SLACK
    if name in ON_GRID:
        assert on_frame_grid(cut.shift), cut
    fw = p.forwarder(cut)
    out = bytearray(p.header())
    rnd = random.Random(2)
    rest = data[cut.offset:]
    j = 0
    while j < len(rest):
        n = rnd.randint(1, 3000)
        out += fw.push(rest[j:j + n])
        j += n
    out += fw.flush()
    seconds, errors = _decode(bytes(out), tmp_path)
    assert errors == ""
    # The new stream's audio plus its shift covers the session to the end,
    # within a codec frame (priming, bit reservoir, block overlap).
    assert seconds + cut.shift == pytest.approx(DURATION, abs=0.15)


@needs_ffmpeg
def test_ogg_pages_are_renumbered_with_valid_crc(fixtures: dict[str, bytes]) -> None:
    data = fixtures["ogg-opus"]
    p = DetectingParser()
    _feed(p, data)
    cut = p.cut(0, 6.0)
    assert cut is not None
    stream = p.header() + p.forwarder(cut).push(data[cut.offset:])
    seqs, granules = [], []
    pos = 0
    while pos < len(stream):
        n = page_length(stream[pos:])
        assert n is not None
        page = bytearray(stream[pos:pos + n])
        crc = struct.unpack_from("<I", page, 22)[0]
        struct.pack_into("<I", page, 22, 0)
        assert ogg_crc(page) == crc
        seqs.append(struct.unpack_from("<I", page, 18)[0])
        granules.append(struct.unpack_from("<q", page, 6)[0])
        pos += n
    assert seqs == list(range(len(seqs)))
    audio = [g for g in granules[2:] if g >= 0]
    assert audio[0] <= 2 * 48000 and audio == sorted(audio)


@needs_ffmpeg
def test_raw_opus_packets_one_per_message(fixtures: dict[str, bytes]) -> None:
    data = fixtures["ogg-opus"]
    packets: list[bytes] = []
    pos, cur = 0, b""
    while pos < len(data):
        n = page_length(data[pos:])
        assert n is not None
        nseg = data[pos + 26]
        lacing = data[pos + 27:pos + 27 + nseg]
        body = pos + 27 + nseg
        for v in lacing:
            cur += data[body:body + v]
            body += v
            if v < 255:
                packets.append(cur)
                cur = b""
        pos += n
    audio = packets[2:]  # after OpusHead and OpusTags
    p, reason = parser_for({"encoding": "opus", "sample_rate": "48000"})
    assert reason is None and p is not None
    for pkt in audio:
        p.feed(pkt)
    assert p.message_framed and p.reason is None
    assert p.seconds == pytest.approx(len(audio) * 0.020, abs=1e-6)
    cut = p.cut(0, 6.0)
    assert cut is not None and cut.time == pytest.approx(6.0, abs=0.021)


def test_raw_opus_rejects_non_packets() -> None:
    p = RawOpusParser()
    p.feed(b"")
    assert p.reason is not None


def test_amr_storage_format() -> None:
    frame = bytes([7 << 3 | 0x04]) + bytes(31)  # AMR-NB 12.2 kbit/s
    data = b"#!AMR\n" + frame * 500
    p = AmrParser(wideband=None)
    _feed(p, data)
    assert p.reason is None and p.header() == b"#!AMR\n"
    assert p.seconds == pytest.approx(10.0)
    cut = p.cut(0, 4.0)
    assert cut is not None and (cut.offset - 6) % 32 == 0 and cut.time == pytest.approx(4.0)


def test_amr_raw_wideband() -> None:
    frame = bytes([8 << 3 | 0x04]) + bytes(60)
    p, reason = parser_for({"encoding": "amr-wb", "sample_rate": "16000"})
    assert reason is None and p is not None
    _feed(p, frame * 100)
    assert p.seconds == pytest.approx(2.0) and p.header() == b""


@pytest.mark.parametrize("rate, grid_frames", [(16000, 160), (8000, 80), (48000, 480), (22050, 441)])
def test_raw_cut_is_on_the_frame_grid(rate: int, grid_frames: int) -> None:
    p, reason = parser_for({"encoding": "linear16", "sample_rate": str(rate)})
    assert p is not None and reason is None
    p.feed(bytes(2 * rate * 3))
    cut = p.cut(0, 1.2345)
    assert cut is not None and on_frame_grid(cut.shift) and cut.offset == 2 * cut.time * rate
    assert (cut.offset // 2) % grid_frames == 0 and 1.2345 - 0.02 < cut.time <= 1.2345
    # Moved forward to the grid when the earliest allowed byte is past it.
    cut = p.cut(2 * 20001, 1.0)
    assert cut is not None and (cut.offset // 2) % grid_frames == 0 and cut.offset >= 2 * 20001


def test_g729_fixed_frames() -> None:
    p = G729Parser()
    p.feed(bytes(1000))
    assert p.seconds == pytest.approx(1.0)
    cut = p.cut(0, 0.5)
    assert cut is not None and cut.offset == 500


@pytest.mark.parametrize("params, needle", [
    ({"encoding": "speex", "sample_rate": "16000"}, "Speex"),
    ({"encoding": "mystery"}, "not supported"),
])
def test_unsupported_encodings(params: dict[str, str], needle: str) -> None:
    p, reason = parser_for(params)
    assert p is None and reason is not None and needle in reason


@pytest.mark.parametrize("head, needle", [
    (b"\0\0\0\x20ftypM4A " + bytes(8), "MP4"),
    (b"FORM\0\0\0\0AIFF" + bytes(8), "AIFF"),
    (b"hello world, not audio", "not recognized"),
])
def test_unrecognized_containers(head: bytes, needle: str) -> None:
    p = DetectingParser()
    p.feed(head)
    assert p.reason is not None and needle in p.reason


class _Recorder:
    """Inner transport that records what it is sent and never answers."""

    def __init__(self, qs: str, log: list[_Recorder]) -> None:
        self.qs = qs
        self.sent: list[Any] = []
        self._never = asyncio.Event()
        log.append(self)

    async def connect(self) -> None:
        pass

    async def send(self, data: Any) -> None:
        self.sent.append(data)

    async def recv(self) -> Any:
        await self._never.wait()

    async def close(self) -> None:
        self._never.set()


@needs_ffmpeg
@pytest.mark.parametrize("name", ["mp3", "ogg-opus", "flac", "webm-opus", "aac"])
async def test_transport_gives_next_stream_a_decodable_start(name: str, tmp_path: Path) -> None:
    """End to end through the transport: 50 s of audio, the next stream opens
    at 35 s and must get audio that decodes from its offset to the end."""
    src = tmp_path / "src.wav"
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i",
                    "sine=frequency=300:duration=50,aformat=sample_rates=16000:channel_layouts=mono", str(src)],
                   check=True)
    enc = tmp_path / "enc.bin"
    subprocess.run([FFMPEG, "-v", "error", "-y", "-i", str(src), *ENCODINGS[name], str(enc)], check=True)
    data = enc.read_bytes()
    streams: list[_Recorder] = []
    clock = FakeClock()
    cfg = SageMakerConfig(endpoint_name="ep", region="us-east-2", max_stream_duration=90.0,
                          handoff_agreement=15.0, handoff_max_overlap=40.0)
    ht = HandoffTransport(cfg, "v1/listen", "model=nova-3", inner_factory=lambda q: _Recorder(q, streams),
                          clock=clock, tick_interval=3600)
    step = len(data) // 500  # 500 sends over 50 s of wall clock
    for i in range(0, len(data), step):
        clock.t += 0.1
        await ht.send(data[i:i + step])
        ht._tick()
        for _ in range(5):
            await asyncio.sleep(0)
    await asyncio.sleep(0.05)
    assert len(streams) == 2
    assert all(isinstance(m, (bytes, bytearray)) and m for m in streams[1].sent)
    assert streams[1].qs == "model=nova-3"
    seconds, errors = _decode(b"".join(streams[1].sent), tmp_path)
    assert errors == ""
    offset = ht._streams[1].info.offset
    assert offset > 25.0
    # It received everything from its offset to what has been sent so far.
    assert seconds + offset == pytest.approx(ht.audio_seconds, abs=0.5)
    await ht.close()


def _pink_noise_vorbis(tmp: Path, fmt: str) -> bytes:
    assert FFMPEG is not None
    r = subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i",
                        "anoisesrc=d=12:c=pink:r=16000,aformat=channel_layouts=mono",
                        "-c:a", "libvorbis", "-f", fmt, "-"], capture_output=True)
    if r.returncode != 0 or not r.stdout:
        pytest.skip("ffmpeg cannot encode Vorbis")
    return r.stdout


def _pcm(data: bytes) -> list[int]:
    assert FFMPEG is not None
    r = subprocess.run([FFMPEG, "-v", "error", "-i", "-", "-f", "s16le", "-ac", "1", "-"],
                       input=data, capture_output=True, check=True)
    return list(struct.unpack(f"<{len(r.stdout) // 2}h", r.stdout))


@needs_ffmpeg
def test_vorbis_block_sizes_reproduce_granule_positions(tmp_path: Path) -> None:
    from deepgram_sagemaker.handoff.formats.vorbis import VorbisBlocks

    data = _pink_noise_vorbis(tmp_path, "ogg")
    packets: list[bytes] = []
    partial = b""
    granules: list[tuple[int, int]] = []  # (packets completed, granule position)
    pos = 0
    while pos < len(data):
        n = data[pos + 26]
        lacing = data[pos + 27:pos + 27 + n]
        p = pos + 27 + n
        for v in lacing:
            partial += data[p:p + v]
            p += v
            if v < 255:
                packets.append(partial)
                partial = b""
        granules.append((len(packets), struct.unpack_from("<q", data, pos + 6)[0]))
        pos = p
    vb = VorbisBlocks(packets[0], packets[2])
    sizes = [vb.blocksize(pk[0]) for pk in packets[3:]]
    total = [0]
    for i, size in enumerate(sizes):
        total.append(total[-1] + vb.skipped(sizes[i - 1] if i else None, size))
    for done, granule in granules[2:-1]:
        assert total[done - 3] == granule


@needs_ffmpeg
@pytest.mark.parametrize("fmt", ["ogg", "matroska"])
def test_vorbis_cut_is_sample_exact(fmt: str, tmp_path: Path) -> None:
    """The new stream decodes to exactly the session's samples from its shift
    on: the first packet, which a decoder returns no audio for, is counted."""
    data = _pink_noise_vorbis(tmp_path, fmt)
    p = DetectingParser()
    _feed(p, data)
    old = _pcm(data)
    for at in (3.0, 6.0, 8.5):
        cut = p.cut(0, at)
        assert cut is not None
        fw = p.forwarder(cut)
        new = _pcm(p.header() + fw.push(data[cut.offset:]) + fw.flush())
        start = round(cut.shift * 16000)
        assert new[2000:10000] == old[start + 2000:start + 10000], (fmt, at, cut)
        if fmt == "ogg":  # any packet can start the new stream, so one is on the grid
            assert on_frame_grid(cut.shift) and abs(cut.time - at) < 0.3, cut



def _simple_block(flags: int, lace: bytes, frames: list[bytes]) -> bytes:
    body = b"\x81\x00\x00" + bytes([flags]) + lace + b"".join(frames)
    return b"\xa3\x40" + bytes([len(body)]) + body


@pytest.mark.parametrize("flags, lace", [
    (0x82, bytes([2, 3, 5])),  # Xiph: three frames, sizes 3 and 5
    (0x86, bytes([2, 0x83, 0xC1])),  # EBML: 3, then 3 + (0x41 - 63) = 5
    (0x84, bytes([2])),  # fixed: three frames of 4 bytes
])
def test_matroska_laced_frames(flags: int, lace: bytes) -> None:
    from deepgram_sagemaker.handoff.formats.matroska import SIMPLE_BLOCK, MatroskaParser

    if flags == 0x84:
        frames = [b"\x10abc", b"\x20abc", b"\x30abc"]
    else:
        frames = [b"\x10ab", b"\x20abcd", b"\x30x"]
    data = _simple_block(flags, lace, frames)
    assert MatroskaParser()._frames(data, 3, SIMPLE_BLOCK) == [0x10, 0x20, 0x30]


def test_wav_next_query_leaves_out_default_channels() -> None:
    from deepgram_sagemaker.handoff.audio import AudioFormat, with_raw_format

    assert with_raw_format("model=flux-general-en", AudioFormat("linear16", 16000, 1)) == (
        "model=flux-general-en&encoding=linear16&sample_rate=16000")
    assert with_raw_format("channels=2", AudioFormat("linear16", 8000, 2)).endswith("&channels=2")


@needs_ffmpeg
@pytest.mark.parametrize("junk", [b"\x00", b"\xff", b"\x00\x00\x00\x00\x00", bytes(range(7, 44))])
@pytest.mark.parametrize("name", list(ENCODINGS))
def test_damaged_stream_resyncs_or_fails_never_freezes(name: str, junk: bytes, fixtures: dict[str, bytes]) -> None:
    """Stray bytes mid-stream (an application framing bug) must either be
    skipped (frame-sync formats) or stop the parser with a reason. A parser
    that silently stops advancing would keep every byte from then on."""
    if name not in fixtures:
        pytest.skip(f"ffmpeg cannot encode {name}")
    data = fixtures[name]
    p = DetectingParser()
    half = len(data) // 2
    _feed(p, data[:half])
    p.feed(junk)
    _feed(p, data[half:], seed=3)
    assert p.reason is not None or p.seconds == pytest.approx(DURATION, abs=0.15), (p.seconds, p.reason)


@needs_ffmpeg
@pytest.mark.parametrize("name", list(ENCODINGS))
def test_truncated_stream_is_not_an_error(name: str, fixtures: dict[str, bytes]) -> None:
    if name not in fixtures:
        pytest.skip(f"ffmpeg cannot encode {name}")
    data = fixtures[name]
    for frac in (0.003, 0.2, 0.7):
        p = DetectingParser()
        _feed(p, data[:int(len(data) * frac)])
        assert p.reason is None
        assert p.seconds <= DURATION * frac + 1.0 or frac < 0.01


def test_matroska_rejects_invalid_element_headers() -> None:
    from deepgram_sagemaker.handoff.formats.matroska import _malformed

    assert _malformed(b"\x00\x81")  # zero first byte
    assert _malformed(b"\x08\x00\x00\x00\x00")  # ID longer than 4 bytes
    assert _malformed(b"\xa3\x00")  # zero first size byte
    assert not _malformed(b"\xa3")  # not complete yet
    assert not _malformed(b"\x1f\x43\xb6\x75\x01")


@needs_ffmpeg
@pytest.mark.parametrize("name", ["ogg-opus", "flac", "ogg-vorbis", "webm-opus"])
async def test_pause_in_sending_does_not_look_like_a_stall(name: str, fixtures: dict[str, bytes]) -> None:
    """After a 40 s pause, the first small chunk does not complete a page or
    frame, so the audio time does not move yet: that is not a stalled parser."""
    import asyncio

    from deepgram_sagemaker import SageMakerConfig
    from deepgram_sagemaker.handoff import HandoffTransport

    from .fakes import FakeClock

    class Rec:
        async def connect(self) -> None: ...
        async def send(self, d: Any) -> None: ...
        async def recv(self) -> Any:
            await asyncio.sleep(3600)
        async def close(self) -> None: ...

    if name not in fixtures:
        pytest.skip(f"ffmpeg cannot encode {name}")
    data, clk = fixtures[name], FakeClock()
    ht = HandoffTransport(SageMakerConfig(endpoint_name="e"), "v1/listen", "model=nova-3",
                          inner_factory=lambda q: Rec(), clock=clk, tick_interval=3600)
    half = len(data) // 2
    for i in range(0, half, 200):
        await ht.send(data[i:min(i + 200, half)])
        clk.t += 0.02
    clk.t += 40
    await ht.send(data[half:half + 200])
    assert ht._disabled_reason is None
    await ht.close()
