"""Live test for stream handoff.

Streams one WAV file at real-time pace through ``AsyncDeepgramClient`` twice
at the same time: once through the handoff transport with a short
``max_stream_duration`` (so it hands off every N seconds), and once through a
single stream with handoff disabled (the baseline). Then it compares them:

* number of handoffs; for each, whether the streams agreed or the cut was
  forced, the overlap and agreement seconds, the anchor and the speaker map
  (from the log);
* WER of the handoff transcript against the baseline (and against a
  reference transcript, if given): overall, within +-5 s of the anchors, and
  elsewhere;
* boundary checks at each anchor: timestamps never go backwards, no word is
  repeated across the anchor, and no gap opens that the baseline does not
  have;
* single-stream shape: what the application receives must look like one
  stream (one request id, one Connected/Metadata, monotonic Results,
  UtteranceEnd and SpeechStarted times, interim results never before the
  last final, contiguous Flux sequence ids and turn indexes, no message type
  the baseline does not send);
* for ``diarize=true``: both runs find 2+ speakers; speaker consistency with
  the baseline (share of aligned words whose labels match under the best
  global label mapping), overall and per stream segment; and no label flip
  at a cutover while the baseline says the same person keeps talking.

Usage (SageMaker endpoint)::

    # Nova-3, with diarization; downloads a public two-speaker sample when
    # --file is omitted and loops it to --min-seconds.
    python -m loadtest.handoff my-endpoint --region us-east-2 \\
        --model nova-3 --language en --diarize \\
        --max-stream-duration 90 --agreement 15 --max-overlap 40

    # Flux STT (v2/listen is selected from the model name)
    python -m loadtest.handoff my-flux-endpoint --region us-east-2 \\
        --model flux-general-en --max-stream-duration 90 --agreement 15 --max-overlap 40

The last block of the output is a PASS/FAIL summary; the exit code is 0 on
PASS and 1 on FAIL.

``--cloud`` runs the same handoff logic against the hosted Deepgram API (it
reads ``DEEPGRAM_API_KEY``) instead of SageMaker. Use it to check the
reconciliation without an endpoint.

The WAV must be uncompressed PCM. By default the PCM is sent raw with
``encoding``/``sample_rate`` parameters; ``--send-wav`` sends the file
unchanged, header included, to exercise WAV detection.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import sys
import time
import urllib.request
import wave
from array import array
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from deepgram import AsyncDeepgramClient

from deepgram_sagemaker import SageMakerConfig, SageMakerTransport
from deepgram_sagemaker.handoff import HandoffTransport

from .wer import compute_wer, edit_distance, normalize_words

CHUNK_SECONDS = 0.1

# Public two-speaker sample (about 96 s, 48 kHz stereo PCM) from Deepgram's
# examples. Downloaded on first use; looped to --min-seconds.
SAMPLE_URL = "https://static.deepgram.com/examples/interview_speech-analytics.wav"
SAMPLE_CACHE = Path.home() / ".cache" / "deepgram-sagemaker-handoff" / "interview_speech-analytics.wav"

# WER of the handoff transcript against the single-stream baseline above
# which the run fails. Two streams of the same model can disagree slightly on
# the same audio, so this is not zero.
DEFAULT_MAX_WER_VS_BASELINE = 0.03


@dataclass
class W:
    text: str
    start: float
    end: float
    speaker: int | None


@dataclass
class Run:
    label: str
    words: list[W] = field(default_factory=list)
    final_starts: list[tuple[float, float]] = field(default_factory=list)  # (start, end) of each final
    turns: list[tuple[int, str]] = field(default_factory=list)  # (turn_index, transcript) per EndOfTurn
    turn_indices: list[int] = field(default_factory=list)
    metadata: list[dict[str, Any]] = field(default_factory=list)
    other: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    msgs: list[dict[str, Any]] = field(default_factory=list)  # every JSON message, in order
    # (arrival time.monotonic(), audio end) of each final result / EndOfTurn
    arrivals: list[tuple[float, float]] = field(default_factory=list)
    t0: float = 0.0  # time.monotonic() when sending started

    @property
    def transcript(self) -> str:
        return " ".join(w.text for w in self.words)


class _WsTransport:
    """Minimal websocket transport to the hosted Deepgram API (``--cloud``)."""

    def __init__(self, path: str, qs: str, api_key: str) -> None:
        self.url = f"wss://api.deepgram.com/{path}?{qs}"
        self.api_key = api_key
        self.ws: Any = None
        self._lock = asyncio.Lock()

    async def connect(self) -> None:
        async with self._lock:
            if self.ws is None:
                import websockets

                headers = {"Authorization": f"Token {self.api_key}"}
                self.ws = await websockets.connect(self.url, additional_headers=headers)

    async def send(self, data: Any) -> None:
        await self.connect()
        await self.ws.send(data)

    async def recv(self) -> Any:
        await self.connect()
        import websockets

        try:
            return await self.ws.recv()
        except websockets.ConnectionClosed:
            return None

    async def close(self) -> None:
        if self.ws is not None:
            await self.ws.close()


class _Factory:
    """One factory per process (the SDK allows one); ``mode`` picks the
    transport for the next connection."""

    def __init__(self, handoff_cfg: SageMakerConfig, base_cfg: SageMakerConfig, cloud_key: str | None) -> None:
        self.handoff_cfg, self.base_cfg, self.cloud_key = handoff_cfg, base_cfg, cloud_key
        self.mode = "handoff"
        self.handoff: HandoffTransport | None = None
        # Raw messages of each inner stream of the handoff session, by stream
        # index, before the handoff transport rewrites them.
        self.taps: list[list[dict[str, Any]]] = []
        self.injections: list[dict[str, Any]] = []  # failures injected with --inject-failure

    def __call__(self, url: str, headers: dict) -> Any:
        from urllib.parse import urlparse

        parsed = urlparse(url)
        path, qs = parsed.path.lstrip("/"), parsed.query
        inner = None
        if self.cloud_key:
            key = self.cloud_key

            def inner(q: str) -> Any:
                return _WsTransport(path, q, key)

        if self.mode == "handoff":
            cfg = self.handoff_cfg

            def make(q: str) -> Any:
                return inner(q) if inner is not None else SageMakerTransport(cfg, path, q)

            def tapped(q: str) -> Any:
                self.taps.append([])
                return _Tap(make(q), self.taps[-1])

            self.handoff = HandoffTransport(self.handoff_cfg, path, qs, inner_factory=tapped)
            return self.handoff
        if inner is not None:
            return _CloudPlain(inner(qs))
        return SageMakerTransport(self.base_cfg, path, qs)


class _Tap:
    """Records the JSON messages an inner stream returns. ``inject`` makes the
    stream fail as a dropped connection would: the pending and later
    ``recv`` and every later ``send`` raise."""

    def __init__(self, inner: Any, sink: list[dict[str, Any]]) -> None:
        self.inner, self.sink = inner, sink
        self.failure: BaseException | None = None
        self._failed = asyncio.Event()
        self._pending: asyncio.Future[Any] | None = None

    def inject(self, exc: BaseException) -> None:
        self.failure = exc
        self._failed.set()

    async def connect(self) -> None:
        connect = getattr(self.inner, "connect", None)
        if connect is not None:
            await connect()

    async def send(self, data: Any) -> None:
        if self.failure is not None:
            raise self.failure
        await self.inner.send(data)

    async def recv(self) -> Any:
        if self.failure is not None:
            raise self.failure
        if self._pending is None:
            self._pending = asyncio.ensure_future(self.inner.recv())
        waiter = asyncio.ensure_future(self._failed.wait())
        try:
            await asyncio.wait({self._pending, waiter}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            waiter.cancel()
        if not self._pending.done():
            assert self.failure is not None
            raise self.failure
        pending, self._pending = self._pending, None
        msg = pending.result()
        if isinstance(msg, (str, bytes, bytearray)) and msg and (msg[:1] in ("{", b"{")):
            try:
                self.sink.append(json.loads(msg))
            except ValueError:
                pass
        return msg

    async def close(self) -> None:
        if self._pending is not None and not self._pending.done():
            self._pending.cancel()
        await self.inner.close()


class _CloudPlain:
    def __init__(self, ws: _WsTransport) -> None:
        self.ws = ws

    async def send(self, data: Any) -> None:
        await self.ws.send(data)

    async def recv(self) -> Any:
        return await self.ws.recv()

    async def __aiter__(self):
        while True:
            msg = await self.recv()
            if msg is None:
                return
            yield msg

    async def close(self) -> None:
        await self.ws.close()


class _LogCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.lines: list[str] = []
        self.times: list[float] = []  # time.monotonic() of each line

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())
        self.times.append(time.monotonic())


def _collect(run: Run, msg: Any, api: str) -> None:
    if isinstance(msg, (bytes, bytearray)):
        return
    data = json.loads(msg) if isinstance(msg, str) else msg
    run.msgs.append(data)
    t = data.get("type")
    run.other[t] = run.other.get(t, 0) + 1
    if t == "Results" and data.get("is_final"):
        run.arrivals.append((time.monotonic(), data["start"] + data["duration"]))
        alt = data["channel"]["alternatives"][0]
        run.final_starts.append((data["start"], data["start"] + data["duration"]))
        for w in alt.get("words") or []:
            run.words.append(W(w.get("punctuated_word") or w["word"], w["start"], w["end"], w.get("speaker")))
    elif t == "TurnInfo":
        run.turn_indices.append(data["turn_index"])
        if data.get("event") == "EndOfTurn":
            if isinstance(data.get("audio_window_end"), (int, float)):
                run.arrivals.append((time.monotonic(), data["audio_window_end"]))
            run.turns.append((data["turn_index"], data.get("transcript", "")))
            for w in data.get("words") or []:
                run.words.append(W(w["word"], w.get("start") or 0.0, w.get("end") or 0.0, None))
    elif t == "Metadata":
        run.metadata.append(data)
    elif t in ("Error",):
        run.errors.append(json.dumps(data))


async def _stream(client: AsyncDeepgramClient, factory: _Factory, mode: str, run: Run, args: argparse.Namespace,
                  audio: Audio, start_at: float) -> None:
    try:
        await _stream_inner(client, factory, mode, run, args, audio, start_at)
    except Exception as exc:  # noqa: BLE001 -- reported in the summary
        run.errors.append(f"{type(exc).__name__}: {exc}")


async def _stream_inner(client: AsyncDeepgramClient, factory: _Factory, mode: str, run: Run,
                        args: argparse.Namespace, audio: Audio, start_at: float) -> None:
    opts: dict[str, Any] = {"model": args.model, **audio.params}
    if args.api == "listen-v2":
        opts.pop("channels", None)
    if args.api == "listen-v1":
        opts.update(interim_results="true", punctuate="true", smart_format="false")
        if args.language:
            opts["language"] = args.language
        if args.diarize:
            opts["diarize"] = "true"
        connect = client.listen.v1.connect
    else:
        connect = client.listen.v2.connect
    factory.mode = mode
    async with connect(**opts) as conn:
        async def reader() -> None:
            async for raw in conn._websocket:  # raw strings, before SDK parsing
                _collect(run, raw, args.api)

        rtask = asyncio.create_task(reader())
        await asyncio.sleep(max(0.0, start_at - time.monotonic()))
        t0 = run.t0 = time.monotonic()
        injector = None
        if mode == "handoff" and args.inject_failure:
            injector = asyncio.create_task(_inject_failures(factory, args.inject_failure, t0, args.speed))
        # Paced by audio time, not bytes: each message is sent when the audio
        # it carries is due.
        for at, data in audio.messages:
            delay = t0 + at / args.speed - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            await conn.send_media(data)
        if injector is not None:
            injector.cancel()
        await conn.send_close_stream()
        try:
            await asyncio.wait_for(rtask, timeout=60)
        except asyncio.TimeoutError:
            run.errors.append("timed out waiting for the stream to finish")
        except Exception as exc:  # noqa: BLE001
            run.errors.append(f"{type(exc).__name__}: {exc}")
        if args.api == "listen-v2":
            _add_open_turn(run)


def _parse_injections(spec: str) -> list[tuple[float, str]]:
    """``45:none,130:open`` -> [(45.0, "none"), (130.0, "open")]."""
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        at, _, cond = part.partition(":")
        cond = cond or "any"
        if cond not in ("any", "none", "open"):
            raise argparse.ArgumentTypeError(f"bad --inject-failure condition {cond!r} (any, none or open)")
        out.append((float(at), cond))
    return sorted(out)


async def _inject_failures(factory: _Factory, specs: list[tuple[float, str]], t0: float, speed: float) -> None:
    """At each session time, once the condition holds (``none``: no next
    stream open or opening; ``open``: a next stream open), makes the primary
    inner stream fail like a dropped connection."""
    for at, cond in specs:
        await asyncio.sleep(max(0.0, t0 + at / speed - time.monotonic()))
        while True:
            ht = factory.handoff
            if ht is not None and ht._primary is not None and ht._failed is None:
                open_ = ht._candidate is not None
                if cond == "any" or (cond == "open" and open_) or (
                        cond == "none" and not open_ and not ht._connecting):
                    break
            await asyncio.sleep(0.05)
        primary = ht._primary
        assert primary is not None
        now = time.monotonic()
        rec = {"at": round((now - t0) * speed, 2), "wall": now, "asked": at, "cond": cond,
               "stream": primary.info.index, "next_open": ht._candidate is not None,
               "audio": round(ht.audio_seconds, 2)}
        factory.injections.append(rec)
        logging.getLogger("deepgram_sagemaker").warning(
            "loadtest: injecting a failure into stream %d at %.2fs (next stream %s)", rec["stream"], rec["at"],
            "open" if rec["next_open"] else "not open")
        primary.transport.inject(ConnectionResetError("injected failure"))


@dataclass
class Audio:
    """What every run sends: query parameters and timed messages."""

    params: dict[str, str]
    messages: list[tuple[float, bytes]]  # (audio time at which to send, bytes)
    seconds: float
    label: str


# ffmpeg output arguments for each --audio-format.
FORMATS = {
    "mp3": ["-c:a", "libmp3lame", "-b:a", "64k", "-f", "mp3"],
    "aac": ["-c:a", "aac", "-b:a", "64k", "-f", "adts"],
    "ogg-opus": ["-c:a", "libopus", "-b:a", "32k", "-f", "ogg"],
    "ogg-vorbis": ["-c:a", "libvorbis", "-f", "ogg"],
    "ogg-flac": ["-c:a", "flac", "-f", "ogg"],
    "flac": ["-c:a", "flac", "-f", "flac"],
    "webm-opus": ["-c:a", "libopus", "-b:a", "32k", "-f", "webm"],
    "mka-vorbis": ["-c:a", "libvorbis", "-f", "matroska"],
    "raw-opus": ["-c:a", "libopus", "-b:a", "32k", "-f", "ogg"],  # sent as one packet per message
}


def _build_audio(args: argparse.Namespace, pcm: bytes, sample_rate: int) -> Audio:
    seconds = len(pcm) / (2 * sample_rate)
    fmt = args.audio_format
    if fmt == "pcm":
        step = int(sample_rate * CHUNK_SECONDS) * 2
        msgs = [(i / (2 * sample_rate), pcm[i:i + step]) for i in range(0, len(pcm), step)]
        return Audio({"encoding": "linear16", "sample_rate": str(sample_rate), "channels": "1"}, msgs, seconds,
                     f"raw linear16 {sample_rate} Hz")
    if fmt == "wav":
        step = int(sample_rate * CHUNK_SECONDS) * 2
        msgs = [(0.0, _wav_header(sample_rate, 1))]
        msgs += [(i / (2 * sample_rate), pcm[i:i + step]) for i in range(0, len(pcm), step)]
        return Audio({}, msgs, seconds, "WAV")
    data = _encode(args, pcm, sample_rate, FORMATS[fmt])
    if fmt == "raw-opus":
        msgs = []
        t = 0.0
        from deepgram_sagemaker.handoff.formats.opus import opus_packet_seconds

        for pkt in _ogg_packets(data)[2:]:
            msgs.append((t, pkt))
            t += opus_packet_seconds(pkt) or 0.02
        return Audio({"encoding": "opus", "sample_rate": "48000"}, msgs, seconds, "raw Opus packets")
    # Containers: cut the bytes into ~0.1 s messages at the parser's marks,
    # and send each when its audio is due. Header bytes go first.
    from deepgram_sagemaker.handoff.formats import DetectingParser

    parser = DetectingParser()
    parser.feed(data)
    inner = parser.inner
    if parser.reason or inner is None:
        raise SystemExit(f"cannot parse the {fmt} audio: {parser.reason}")
    marks = list(inner._marks)
    msgs = []
    pos = 0
    next_at = 0.0
    for offset, t, _ in marks:
        if t >= next_at and offset > pos:
            msgs.append((max(0.0, t - CHUNK_SECONDS), data[pos:offset]))
            pos = offset
            next_at = t + CHUNK_SECONDS
    msgs.append((parser.seconds, data[pos:]))
    return Audio({}, msgs, seconds, f"{fmt} ({len(data)} bytes, {parser.describe()})")


def _encode(args: argparse.Namespace, pcm: bytes, sample_rate: int, out_args: list[str]) -> bytes:
    import shutil
    import subprocess

    ffmpeg = args.ffmpeg or shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("--audio-format needs ffmpeg (on PATH or --ffmpeg)")
    r = subprocess.run([ffmpeg, "-v", "error", "-f", "s16le", "-ar", str(sample_rate), "-ac", "1", "-i", "-",
                        *out_args, "-"], input=pcm, capture_output=True)
    if r.returncode != 0:
        raise SystemExit(f"ffmpeg failed: {r.stderr.decode(errors='replace')[:500]}")
    return r.stdout


def _ogg_packets(data: bytes) -> list[bytes]:
    packets, cur, pos = [], b"", 0
    while pos + 27 <= len(data):
        nseg = data[pos + 26]
        lacing = data[pos + 27:pos + 27 + nseg]
        body = pos + 27 + nseg
        for v in lacing:
            cur += data[body:body + v]
            body += v
            if v < 255:
                packets.append(cur)
                cur = b""
        pos = body
    return packets


def _norm(text: str) -> str:
    out = normalize_words(text)
    return out[0] if out else ""


def _window(words: list[W], lo: float, hi: float) -> list[W]:
    return [w for w in words if lo <= (w.start + w.end) / 2 < hi]


def _wer_words(ref: list[W], hyp: list[W]) -> tuple[int, int]:
    r = [_norm(w.text) for w in ref]
    h = [_norm(w.text) for w in hyp]
    return edit_distance(r, h), len(r)


def _add_open_turn(run: Run) -> None:
    """Words of a Flux turn still open when the stream closed (no EndOfTurn
    came for it): its latest TurnInfo, so the transcript covers all audio."""
    last = next((m for m in reversed(run.msgs) if m.get("type") == "TurnInfo"), None)
    if last is None or last.get("event") == "EndOfTurn":
        return
    for w in last.get("words") or []:
        run.words.append(W(w["word"], w.get("start") or 0.0, w.get("end") or 0.0, None))


def _eots(run: Run) -> list[dict[str, Any]]:
    return [m for m in run.msgs if m.get("type") == "TurnInfo" and m.get("event") == "EndOfTurn"]


def _report_turns(base: Run, handoff: Run, control: Run | None, anchors: list[float]) -> None:
    """Matches each baseline EndOfTurn to the handoff's by audio_window_end
    (within 1.5 s) and prints count, timing and transcript differences, near
    a cut (an anchor inside the baseline turn or within 5 s of its end) and
    elsewhere. A baseline turn with no match, or two baseline turns matched
    by one handoff turn, points at a split or merged turn."""
    for label, other in (("handoff", handoff), ("baseline2", control)):
        if other is None:
            continue
        b, h = _eots(base), _eots(other)
        used: set[int] = set()
        deltas: list[float] = []
        unmatched_near = unmatched_far = text_near = text_far = 0
        for t in b:
            end = t.get("audio_window_end", 0.0)
            start = t.get("audio_window_start", 0.0)
            near = any(start - 1.0 <= a <= end + 5.0 for a in anchors)
            cands = [(abs(x.get("audio_window_end", 0.0) - end), i) for i, x in enumerate(h) if i not in used]
            cands = [c for c in cands if c[0] <= 1.5]
            if not cands:
                unmatched_near += near
                unmatched_far += not near
                continue
            _, i = min(cands)
            used.add(i)
            deltas.append(h[i].get("audio_window_end", 0.0) - end)
            if _norm_text(h[i].get("transcript", "")) != _norm_text(t.get("transcript", "")):
                text_near += near
                text_far += not near
        deltas.sort()
        pick = lambda q: deltas[min(len(deltas) - 1, int(q * len(deltas)))] if deltas else 0.0  # noqa: E731
        print(f"EndOfTurn {label} vs baseline: {len(h)} vs {len(b)} turns; unmatched baseline turns near cuts "
              f"{unmatched_near}, elsewhere {unmatched_far}; extra {label} turns {len(h) - len(used)}; "
              f"end-time delta p10 {pick(0.1):+.3f} p50 {pick(0.5):+.3f} p90 {pick(0.9):+.3f} "
              f"max |{max((abs(d) for d in deltas), default=0.0):.3f}| s; transcript differs near cuts "
              f"{text_near}, elsewhere {text_far}")


def _norm_text(text: str) -> str:
    return " ".join(normalize_words(text))


def _split_errors(ref: list[W], hyp: list[W], near: Callable[[W], bool]) -> tuple[int, int, int, int]:
    """Word differences between two whole transcripts, each counted near an
    anchor or elsewhere by the time of the words involved: ``(errors near,
    reference words near, errors elsewhere, reference words elsewhere)``.
    Aligning the whole transcript first keeps a word whose time moves a few
    milliseconds across a window edge from counting as two errors."""
    import difflib

    sm = difflib.SequenceMatcher(a=[_norm(w.text) for w in ref], b=[_norm(w.text) for w in hyp], autojunk=False)
    e_near = e_far = 0
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        words = ref[i1:i2] or hyp[j1:j2]
        if any(near(w) for w in words):
            e_near += max(i2 - i1, j2 - j1)
        else:
            e_far += max(i2 - i1, j2 - j1)
    n_near = sum(1 for w in ref if near(w))
    return e_near, n_near, e_far, len(ref) - n_near


def _aligned(base: list[W], hyp: list[W], chunk: float = 60.0) -> list[tuple[W, W]]:
    """Pairs of baseline and handoff words with the same text at about the
    same time, aligned chunk by chunk (the alignment is quadratic)."""
    from deepgram_sagemaker.handoff.words import Word, align

    if not base or not hyp:
        return []
    end = max(base[-1].end, hyp[-1].end)
    out: list[tuple[W, W]] = []
    lo = 0.0
    while lo <= end:
        b = [w for w in base if lo <= (w.start + w.end) / 2 < lo + chunk]
        h = [w for w in hyp if lo <= (w.start + w.end) / 2 < lo + chunk]
        pairs = align([Word(_norm(w.text), w.start, w.end) for w in b],
                      [Word(_norm(w.text), w.start, w.end) for w in h])
        out.extend((b[i], h[j]) for i, j in pairs)
        lo += chunk
    return out


def _best_label_mapping(pairs: list[tuple[W, W]]) -> dict[int, int]:
    """Baseline label -> handoff label maximizing the words that agree
    (exhaustive for up to 7 labels, greedy beyond)."""
    from collections import Counter
    from itertools import permutations

    votes: Counter[tuple[int, int]] = Counter(
        (b.speaker, h.speaker) for b, h in pairs if b.speaker is not None and h.speaker is not None)
    bl = sorted({b for b, _ in votes})
    hl = sorted({h for _, h in votes})
    if not bl:
        return {}
    if len(bl) <= 7 and len(hl) <= 7:
        best: tuple[int, dict[int, int]] = (-1, {})
        pad = hl + [None] * max(0, len(bl) - len(hl))  # type: ignore[list-item]
        for perm in permutations(pad, len(bl)):
            m = {b: h for b, h in zip(bl, perm) if h is not None}
            score = sum(votes[(b, h)] for b, h in m.items())
            if score > best[0]:
                best = (score, m)
        return best[1]
    mapping: dict[int, int] = {}
    used: set[int] = set()
    for (bs, hs), _ in votes.most_common():
        if bs not in mapping and hs not in used:
            mapping[bs] = hs
            used.add(hs)
    return mapping


def _consistency(pairs: list[tuple[W, W]], mapping: dict[int, int], lo: float = -1e9,
                 hi: float = 1e9) -> tuple[int, int]:
    agree = total = 0
    for b, h in pairs:
        if b.speaker is None or h.speaker is None or not lo <= (h.start + h.end) / 2 < hi:
            continue
        total += 1
        agree += int(mapping.get(b.speaker) == h.speaker)
    return agree, total


def _speakers(words: list[W], min_words: int = 5) -> dict[int, int]:
    from collections import Counter

    c = Counter(w.speaker for w in words if w.speaker is not None)
    return {k: v for k, v in sorted(c.items()) if v >= min_words}


def _shape_problems(run: Run, api: str, base: Run | None) -> list[str]:
    """Differences between what the application got and what one stream sends."""
    problems: list[str] = []
    msgs = run.msgs
    types = [m.get("type") for m in msgs]
    ids: set[str] = set()
    for m in msgs:
        if m.get("type") == "Results":
            rid = (m.get("metadata") or {}).get("request_id")
            if rid:
                ids.add(rid)
        if m.get("request_id"):
            ids.add(m["request_id"])
    if len(ids) > 1:
        problems.append(f"{len(ids)} request ids: {sorted(ids)}")
    if api == "listen-v1":
        n_meta = types.count("Metadata")
        if n_meta > 1 or (n_meta == 1 and types[-1] != "Metadata"):
            problems.append(f"Metadata appears {n_meta} time(s), last message is {types[-1] if types else None}")
        final_end = 0.0
        interim_back = final_back = 0
        for m in msgs:
            if m.get("type") != "Results":
                continue
            if m["start"] < final_end - 1e-3:
                if m.get("is_final"):
                    final_back += 1
                else:
                    interim_back += 1
            if m.get("is_final"):
                final_end = max(final_end, m["start"] + m["duration"])
        if final_back:
            problems.append(f"{final_back} final Results start before the previous final ended")
        if interim_back:
            problems.append(f"{interim_back} interim Results start before the last final ended")
        for t, key in (("UtteranceEnd", "last_word_end"), ("SpeechStarted", "timestamp")):
            vals = [m.get(key, 0.0) for m in msgs if m.get("type") == t]
            back = sum(1 for a, b in zip(vals, vals[1:]) if b < a - 1e-3)
            if back:
                problems.append(f"{t} {key} goes backwards {back} time(s)")
    else:
        if types.count("Connected") != 1 or (types and types[0] != "Connected"):
            problems.append(f"Connected appears {types.count('Connected')} time(s); first message {types[:1]}")
        seqs = [m["sequence_id"] for m in msgs if "sequence_id" in m]
        if seqs and seqs != list(range(seqs[0], seqs[0] + len(seqs))):
            bad = sum(1 for a, b in zip(seqs, seqs[1:]) if b != a + 1)
            problems.append(f"sequence_id not contiguous at {bad} place(s)")
        idx = [m["turn_index"] for m in msgs if m.get("type") == "TurnInfo"]
        if any(b < a for a, b in zip(idx, idx[1:])):
            problems.append("turn_index goes backwards")
        if idx and sorted(set(idx)) != list(range(min(idx), min(idx) + len(set(idx)))):
            problems.append("turn_index skips values")
        starts = [m["turn_index"] for m in msgs if m.get("type") == "TurnInfo" and m.get("event") == "StartOfTurn"]
        if len(starts) != len(set(starts)):
            problems.append("a turn has two StartOfTurn events")
        wins = [m.get("audio_window_end", 0.0) for m in msgs if m.get("type") == "TurnInfo"]
        if any(b < a - 1e-3 for a, b in zip(wins, wins[1:])):
            problems.append("audio_window_end goes backwards")
    if base is not None:
        extra = {t for t in types if t} - {m.get("type") for m in base.msgs}
        if extra:
            problems.append(f"message types the single stream did not send: {sorted(extra)}")
    return problems


HANDOFF_RE = re.compile(r"handoff #(\d+): (agreed|forced) after ([\d.]+)s of overlap, agreement ([\d.]+)s/([\d.]+)s")


def _diff_ops(ref: list[W], hyp: list[W]) -> list[tuple[str, list[W], list[W]]]:
    import difflib

    sm = difflib.SequenceMatcher(a=[_norm(w.text) for w in ref], b=[_norm(w.text) for w in hyp], autojunk=False)
    return [(op, ref[i1:i2], hyp[j1:j2]) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal"]


def _fmt_plain(ws: list[W]) -> str:
    return " ".join(f"{w.text}@{w.start:.2f}" for w in ws)


def _expected_handoffs(audio_seconds: float, cfg: SageMakerConfig) -> tuple[int, int]:
    """Bounds on the handoff count for a real-time run.

    Stream k is created when stream k-1 is ``handoff_open_at`` old, so it is
    created at about ``k * open_at``. Its handoff is done by
    ``k * open_at + handoff_max_overlap`` (plus connect time and the pending
    check: 10 s of slack), and not before ``k * open_at + handoff_agreement``.
    """
    open_at = cfg.handoff_open_at
    slack = 10.0
    lo = max(0, int((audio_seconds - cfg.handoff_max_overlap - slack) // open_at))
    hi = max(0, int((audio_seconds - cfg.handoff_agreement) // open_at))
    return lo, hi


def _stream_words(taps: list[list[dict[str, Any]]], logs: list[str]) -> list[list[W]]:
    """Each inner stream's own final words (its own speaker labels), moved onto
    the session timeline with the audio offset from the log."""
    offsets = {0: 0.0}
    for line in logs:
        m = re.search(r"stream (\d+) open after [\d.]+s; audio offset ([\d.]+)s", line)
        if m:
            offsets[int(m.group(1))] = float(m.group(2))
    out: list[list[W]] = []
    for i, msgs in enumerate(taps):
        off = offsets.get(i, 0.0)
        ws: list[W] = []
        for m in msgs:
            if m.get("type") == "Results" and m.get("is_final"):
                for w in (m.get("channel") or {}).get("alternatives", [{}])[0].get("words") or []:
                    ws.append(W(w.get("punctuated_word") or w["word"], w["start"] + off, w["end"] + off,
                                w.get("speaker")))
        out.append(ws)
    return out


def _relabel_bound(pairs: list[tuple[W, W]]) -> tuple[int, int]:
    """Most aligned words any relabeling of the handoff labels could make
    agree with the baseline (each handoff label maps to its best baseline
    label)."""
    from collections import Counter

    votes: Counter[tuple[int, int]] = Counter(
        (h.speaker, b.speaker) for b, h in pairs if b.speaker is not None and h.speaker is not None)
    best: dict[int, int] = {}
    for (h, _), n in votes.items():
        best[h] = max(best.get(h, 0), n)
    return sum(best.values()), sum(votes.values())


def _report(args: argparse.Namespace, handoff: Run, base: Run | None, logs: list[str], reference: str | None,
            audio_seconds: float, cfg: SageMakerConfig, taps: list[list[dict[str, Any]]] | None = None,
            control: Run | None = None, log_times: list[float] | None = None,
            injections: list[dict[str, Any]] | None = None) -> int:
    print("=" * 78)
    handoff_lines = [line for line in logs if line.startswith("handoff #")]
    anchors = [float(m.group(1)) for line in handoff_lines for m in [re.search(r"anchor=([\d.]+)s", line)] if m]
    parsed = [m.groups() for line in handoff_lines for m in [HANDOFF_RE.match(line)] if m]
    print(f"handoffs: {len(handoff_lines)} (open at stream age {cfg.handoff_open_at:.0f}s, agreement "
          f"{cfg.handoff_agreement:.0f}s, max overlap {cfg.handoff_max_overlap:.0f}s)")
    for line in handoff_lines:
        print("  " + line)
    lags = [m.groups() for line in handoff_lines
            for m in [re.search(r"behind live audio: old ([\d.]+)s, new ([\d.]+)s", line)] if m]
    if parsed:
        print("  #   kind    overlap  agreement  anchor     final results behind live: old  new")
        for k, ((n, kind, overlap, agreement, _), t) in enumerate(zip(parsed, anchors)):
            lag = f"{float(lags[k][0]):5.2f}s {float(lags[k][1]):5.2f}s" if k < len(lags) else ""
            print(f"  {n:<3} {kind:<7} {float(overlap):6.1f}s  {float(agreement):7.1f}s  {t:9.3f}s  {lag}")
    notes = [line for line in logs if any(k in line for k in ("abandoning", "timed out", "disabled", "unexpectedly",
                                                                "failed", "did not finish"))]
    for line in notes:
        print("  note: " + line)
    print(f"handoff run: {len(handoff.words)} words, messages={handoff.other}, errors={handoff.errors}")
    if base is not None:
        print(f"baseline run: {len(base.words)} words, messages={base.other}, errors={base.errors}")

    checks: list[tuple[str, bool, str]] = []
    warns: list[str] = []

    lo, hi = _expected_handoffs(audio_seconds, cfg)
    if injections:
        # Each failure cuts over early or adds a replacement stream.
        lo, hi = max(0, lo - len(injections)), hi + len(injections)
    checks.append(("handoff count", lo <= len(handoff_lines) <= max(hi, lo),
                   f"{len(handoff_lines)} (expected {lo}..{max(hi, lo)})"))
    n_forced = sum(1 for p in parsed if p[1] == "forced")
    print(f"agreed: {len(parsed) - n_forced}, forced: {n_forced}")
    if n_forced:
        warns.append(f"{n_forced} of {len(parsed)} handoffs were forced (streams did not agree in time)")
    checks.append(("no session errors", not handoff.errors, "; ".join(handoff.errors) or "none"))

    back = sum(1 for a, b in zip(handoff.words, handoff.words[1:]) if b.start < a.start - 1e-6)
    seg_back = sum(1 for a, b in zip(handoff.final_starts, handoff.final_starts[1:]) if b[0] < a[1] - 1e-3)
    checks.append(("timestamps monotonic", back + seg_back == 0,
                   f"{back} word start regressions, {seg_back} final segments before previous end"))
    shape = _shape_problems(handoff, args.api, base)
    checks.append(("looks like a single stream to the application", not shape, "; ".join(shape) or "no differences"))
    if base is not None:
        base_shape = _shape_problems(base, args.api, None)
        if base_shape:
            warns.append(f"the single-stream baseline itself shows: {'; '.join(base_shape)}")
    if args.api == "listen-v2":
        ends = [t for t, _ in handoff.turns]
        dup = len(ends) - len(set(ends))
        gaps = sum(1 for a, b in zip(ends, ends[1:]) if b != a + 1)
        checks.append(("one EndOfTurn per turn, no skipped turn", dup + gaps == 0,
                       f"{dup} duplicate EndOfTurn, {gaps} skipped indices; {len(ends)} turns"
                       + (f" (baseline {len(base.turns)})" if base else "")))
        if base is not None:
            _report_turns(base, handoff, control, anchors)

    if base is not None:
        if base.errors:
            warns.append(f"baseline run had errors ({'; '.join(base.errors)}); WER vs baseline covers only "
                         f"what it returned")
        wer = compute_wer(base.transcript, handoff.transcript)
        ok = wer is not None and (wer <= args.max_wer_vs_baseline or bool(base.errors))
        checks.append(("WER vs single-stream baseline", ok,
                       f"{wer:.4f} (limit {args.max_wer_vs_baseline})" if wer is not None else "n/a"))
        near = lambda w: any(abs((w.start + w.end) / 2 - t) < 5.0 for t in anchors)  # noqa: E731
        e_near, n_near, e_far, n_far = _split_errors(base.words, handoff.words, near)
        print(f"word errors handoff  vs baseline: total {e_near + e_far}/{n_near + n_far}; within +-5 s of anchors"
              f" {e_near}/{n_near} ({e_near / n_near if n_near else 0:.4f}); elsewhere {e_far}/{n_far}"
              f" ({e_far / n_far if n_far else 0:.4f})")
        if control is not None:
            if control.errors:
                warns.append(f"baseline2 run had errors: {'; '.join(control.errors)}")
            c_near, _, c_far, _ = _split_errors(base.words, control.words, near)
            cwer = compute_wer(base.transcript, control.transcript)
            print(f"word errors baseline2 vs baseline: total {c_near + c_far}/{n_near + n_far}; within +-5 s of "
                  f"anchors {c_near}/{n_near}; elsewhere {c_far}/{n_far}  (nondeterminism floor)")
            print(f"WER handoff vs baseline {wer:.4f}  |  WER baseline2 vs baseline "
                  f"{cwer:.4f}" if wer is not None and cwer is not None else "WER n/a")
    if reference:
        for run in [handoff] + ([base] if base else []):
            wer = compute_wer(reference, run.transcript)
            print(f"WER {run.label} vs reference: {wer:.4f}" if wer is not None else f"WER {run.label}: n/a")

    pairs = _aligned(base.words, handoff.words) if (base and args.diarize) else []
    mapping = _best_label_mapping(pairs)
    dup_total = 0
    flips: list[str] = []
    seam_total: list[int] = []
    raw_streams = _stream_words(taps, logs) if taps else []
    raw_offsets = {int(m.group(1)): float(m.group(2)) for line in logs
                   for m in [re.search(r"stream (\d+) open after [\d.]+s; audio offset ([\d.]+)s", line)] if m}
    for i, t in enumerate(anchors, 1):
        print(f"-- anchor {i} at {t:.3f}s")
        fmt_w = lambda ws: " ".join(  # noqa: E731
            f"{w.text}[{w.start:.2f}{'' if w.speaker is None else ' s%d' % w.speaker}]" for w in ws)
        print("   handoff : " + fmt_w(_window(handoff.words, t - 3, t + 3)))
        if base is not None:
            print("   baseline: " + fmt_w(_window(base.words, t - 3, t + 3)))
            errs, n = _wer_words(_window(base.words, t - 5, t + 5), _window(handoff.words, t - 5, t + 5))
            print(f"   local word errors +-5 s vs baseline: {errs}/{n}")
            for label, other in (("handoff", handoff), ("baseline2", control)):
                if other is None:
                    continue
                ops = _diff_ops(_window(base.words, t - 5, t + 5), _window(other.words, t - 5, t + 5))
                print(f"   {label} vs baseline diffs +-5 s: {len(ops)}")
                for op, bb, hh in ops:
                    side = "before" if (bb or hh)[0].start < t else "after"
                    print(f"      {op:7} {side:6} baseline [{_fmt_plain(bb)}] {label} [{_fmt_plain(hh)}]")
        if raw_streams and i < len(raw_streams):
            # The seam: on the audio up to the cut that both streams
            # transcribed (B from a few seconds after its offset), do they say
            # the same words? After the cut only B's words are used.
            lo_s, hi_s = max(t - 5, raw_offsets.get(i, 0.0) + 3.0), t + 0.3
            ops = _diff_ops(_window(raw_streams[i - 1], lo_s, hi_s), _window(raw_streams[i], lo_s, hi_s))
            # A word whose midpoint sits on the window edge can fall inside on
            # one stream and outside on the other: not a disagreement.
            ops = [o for o in ops if not all(
                min(abs((w.start + w.end) / 2 - lo_s), abs((w.start + w.end) / 2 - hi_s)) < 0.4
                for w in o[1] + o[2])]
            seam_total.append(len(ops))
            print(f"   stream {i - 1} vs stream {i} on audio both transcribed ({lo_s:.1f}-{hi_s:.1f}s): "
                  f"{len(ops)} diffs")
            for op, bb, hh in ops:
                print(f"      {op:7} stream {i - 1} [{_fmt_plain(bb)}] stream {i} [{_fmt_plain(hh)}]")
        before = _window(handoff.words, t - 2, t)
        after = _window(handoff.words, t, t + 2)
        # A repeat counts only if the handoff has the word more often around
        # the cut than the baseline (real speech repeats words too).
        from collections import Counter

        base_near = Counter(_norm(w.text) for w in _window(base.words, t - 2, t + 2)) if base is not None else Counter()
        hand_near = Counter(_norm(w.text) for w in _window(handoff.words, t - 2, t + 2))
        dups = [(a.text, b.text) for a in before[-2:] for b in after[:2]
                if _norm(a.text) == _norm(b.text) and abs(b.start - a.start) < 1.0
                and hand_near[_norm(a.text)] > base_near[_norm(a.text)]]
        dup_total += len(dups)
        prev = [w for w in handoff.words if w.end <= t + 0.5]
        nxt = [w for w in handoff.words if prev and w.start >= prev[-1].end - 1e-6]
        if prev and nxt and base is not None:
            # Timestamps jitter between streams: a baseline word in the gap is
            # missing only if the handoff has no word with that text nearby.
            missing = [w for w in base.words if prev[-1].end + 0.05 < (w.start + w.end) / 2 < nxt[0].start - 0.05
                       and not any(_norm(h.text) == _norm(w.text) for h in _window(handoff.words, w.start - 1.0,
                                                                                    w.end + 1.0))]
            print(f"   gap at anchor {nxt[0].start - prev[-1].end:.2f}s; baseline words inside it: "
                  f"{[w.text for w in missing] or 'none'}; repeated words: {dups or 'none'}")
            if missing:
                warns.append(f"anchor {t:.2f}s: baseline has {len(missing)} word(s) inside the handoff gap")
        if pairs:
            a1, n1 = _consistency(pairs, mapping, t - 20, t)
            a2, n2 = _consistency(pairs, mapping, t, t + 20)
            print(f"   speaker consistency with baseline (global mapping): 20 s before {a1}/{n1}, "
                  f"20 s after {a2}/{n2}")
            # Label flip: the aligned words just before and just after the cut
            # belong to the same baseline speaker but get different labels.
            pb = [p for p in pairs if (p[1].start + p[1].end) / 2 < t][-1:]
            pa = [p for p in pairs if (p[1].start + p[1].end) / 2 >= t][:1]
            if pb and pa and pb[0][0].speaker == pa[0][0].speaker and pb[0][1].speaker != pa[0][1].speaker:
                flips.append(f"{t:.2f}s ({pb[0][1].text}=s{pb[0][1].speaker} -> {pa[0][1].text}=s{pa[0][1].speaker},"
                             f" baseline s{pb[0][0].speaker} for both)")
            elif pb and pa:
                print(f"   cutover words: '{pb[0][1].text}' s{pb[0][1].speaker} | '{pa[0][1].text}' "
                      f"s{pa[0][1].speaker} (baseline s{pb[0][0].speaker} | s{pa[0][0].speaker})")
    checks.append(("no repeated words across anchors", dup_total == 0, f"{dup_total} repeats"))
    if injections:
        _report_injections(handoff, base, control, logs, log_times or [], injections, args.speed, checks, warns)
    if seam_total:
        checks.append(("old and new stream agree near every cut", sum(seam_total) == 0,
                       f"diffs per cut {seam_total}"))
    if args.diarize:
        maps = [line.split("speaker_map=")[1].split(";")[0] for line in handoff_lines if "speaker_map=" in line]
        print(f"speaker maps per handoff (new stream label -> session label): {maps}")
        hs = _speakers(handoff.words)
        detail = f"handoff {hs}"
        ok = len(hs) >= 2
        if base is not None:
            bs = _speakers(base.words)
            detail += f", baseline {bs} (label: words, labels with >= 5 words)"
            ok = ok and len(bs) >= 2
        checks.append(("diarization exercised (2+ speakers in each run)", ok, detail))
        if pairs:
            agree, total = _consistency(pairs, mapping)
            share = agree / total if total else 0.0
            print(f"baseline -> handoff label mapping (best global): {mapping}")
            bounds = [0.0] + anchors + [audio_seconds + 1]
            segs = []
            for a, b in zip(bounds, bounds[1:]):
                sa, sn = _consistency(pairs, mapping, a, b)
                segs.append(f"{a:.0f}-{b:.0f}s {sa}/{sn}")
            print("speaker consistency per stream segment: " + ", ".join(segs))
            if taps:
                # Separate the streams' own diarization from the remap: for
                # each stream's segment, the best any relabeling of that
                # stream's own labels could do, vs what the session got.
                # Assumes stream k is primary from anchor k to anchor k+1 (no
                # candidate abandoned mid-session).
                raw = _stream_words(taps, logs)
                print("per stream (own labels in its segment; session = after remap, bound = best relabeling):")
                for k, (a, b) in enumerate(zip(bounds, bounds[1:])):
                    if k >= len(raw):
                        break
                    seg = [w for w in raw[k] if a <= (w.start + w.end) / 2 < b]
                    sp = _aligned([w for w in base.words if a <= (w.start + w.end) / 2 < b], seg)  # type: ignore[union-attr]
                    bn, bt = _relabel_bound(sp)
                    sa, sn = _consistency(pairs, mapping, a, b)
                    labels = _speakers(seg, min_words=1)
                    print(f"  stream {k} {a:.0f}-{b:.0f}s own labels {labels}: session {sa}/{sn}, bound {bn}/{bt}")
                for i, t in enumerate(anchors, 1):
                    if i >= len(raw):
                        break
                    fmt_r = lambda ws: " ".join(f"{w.text}[s{w.speaker}]" for w in ws)  # noqa: E731
                    print(f"  cut {i} at {t:.2f}s")
                    print(f"    stream {i - 1} own: {fmt_r(_window(raw[i - 1], t - 3, t + 3))}")
                    print(f"    stream {i} own: {fmt_r(_window(raw[i], t - 3, t + 3))}")
            if control is not None:
                cpairs = _aligned(base.words, control.words)
                ca, ct = _consistency(cpairs, _best_label_mapping(cpairs))
                print(f"speaker consistency baseline2 vs baseline (control): {ca}/{ct} = "
                      f"{ca / ct if ct else 0:.4f}")
            checks.append(("speaker consistency vs baseline", share >= args.min_speaker_consistency,
                           f"{agree}/{total} = {share:.4f} of aligned words (limit {args.min_speaker_consistency})"))
            checks.append(("no speaker label flip at a cutover", not flips, "; ".join(flips) or "none"))
    if handoff.metadata:
        md = handoff.metadata[-1]
        print(f"session Metadata: duration={md.get('duration')} request_id={md.get('request_id')} "
              f"handoff={md.get('handoff')}")
    if args.verbose:
        print(f"handoff transcript:\n{handoff.transcript}\n")
    if args.out:
        Path(args.out).write_text(json.dumps({
            "handoff": [w.__dict__ for w in handoff.words],
            "baseline": [w.__dict__ for w in base.words] if base else None,
            "baseline2": [w.__dict__ for w in control.words] if control else None,
            "streams": [[w.__dict__ for w in ws] for ws in raw_streams],
            "eot": {name: _eots(r) for name, r in (("handoff", handoff), ("baseline", base),
                                                   ("baseline2", control)) if r is not None},
            "logs": logs,
            "injections": [{k: v for k, v in r.items() if k != "wall"} for r in (injections or [])],
        }, indent=1))

    print("=" * 78)
    for name, ok, detail in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    for w in warns:
        print(f"WARN  {w}")
    passed = all(ok for _, ok, _ in checks)
    print(f"RESULT: {'PASS' if passed else 'FAIL'} ({len(handoff_lines)} handoffs, {n_forced} forced, "
          f"{audio_seconds:.0f}s audio, api={args.api}, model={args.model}, diarize={args.diarize})")
    return 0 if passed else 1


def _report_injections(handoff: Run, base: Run | None, control: Run | None, logs: list[str],
                       log_times: list[float], injections: list[dict[str, Any]], speed: float,
                       checks: list[tuple[str, bool, str]], warns: list[str]) -> None:
    """Per injected failure: how the session recovered, how late results
    were, and the words lost or repeated against the baseline."""
    from statistics import median

    def lateness(run: Run, lo: float, hi: float) -> list[float]:
        return [arr - (run.t0 + end / speed) for arr, end in run.arrivals if lo <= end < hi]

    def fmt(xs: list[float]) -> str:
        return f"median {median(xs):5.2f}s max {max(xs):5.2f}s (n={len(xs)})" if xs else "n/a"

    recovered = 0
    for k, rec in enumerate(injections, 1):
        at, wall = rec["at"], rec["wall"]
        kind = "cut over to the open next stream" if rec["next_open"] else "replacement stream"
        print(f"-- injected failure {k}: stream {rec['stream']} at {at:.2f}s (asked {rec['asked']}:{rec['cond']}), "
              f"{kind}")
        later = [(tm, line) for tm, line in zip(log_times, logs) if tm >= wall]
        for tm, line in later:
            if line.startswith("stream handoff:") and any(s in line for s in (
                    "failed", "replacement", "cutting over", "no working replacement")) or line.startswith("handoff #"):
                print(f"   +{tm - wall:6.2f}s {line[:220]}")
            if line.startswith("handoff #"):
                break
        cut = next((tm for tm, line in later if line.startswith("handoff #")), None)
        if cut is not None and cut - wall < 120:
            recovered += 1
        print(f"   cutover {('%.2fs' % (cut - wall)) if cut is not None else 'never'} after the failure")
        first = next((arr for arr, end in handoff.arrivals if end > at and arr >= wall), None)
        print(f"   first final result past the failure arrived "
              f"{('%.2fs' % (first - wall)) if first is not None else 'never'} after it")
        print(f"   result lateness, audio {at:.0f}-{at + 30:.0f}s: handoff {fmt(lateness(handoff, at, at + 30))}"
              + (f"; baseline {fmt(lateness(base, at, at + 30))}" if base is not None else ""))
        if base is None:
            continue
        lo, hi = at - 15, at + 15
        for label, other in (("handoff", handoff), ("baseline2", control)):
            if other is None:
                continue
            ops = _diff_ops(_window(base.words, lo, hi), _window(other.words, lo, hi))
            lost = sum(len(bb) for op, bb, _ in ops if op == "delete")
            extra = sum(len(hh) for op, _, hh in ops if op == "insert")
            sub = sum(max(len(bb), len(hh)) for op, bb, hh in ops if op == "replace")
            print(f"   {label:9} vs baseline, {lo:.0f}-{hi:.0f}s: {lost} lost, {extra} extra, {sub} substituted "
                  f"({len(_window(base.words, lo, hi))} baseline words)")
            for op, bb, hh in ops:
                print(f"      {op:7} baseline [{_fmt_plain(bb)}] {label} [{_fmt_plain(hh)}]")
            if label == "handoff":
                rec.update(lost=lost, extra=extra, substituted=sub)
            else:
                rec.update(control_lost=lost, control_extra=extra, control_substituted=sub)
        if rec.get("lost", 0) + rec.get("extra", 0) > rec.get("control_lost", 0) + rec.get("control_extra", 0):
            warns.append(f"injected failure {k} at {at:.1f}s: {rec.get('lost')} lost / {rec.get('extra')} extra "
                         f"words vs baseline (baseline2 {rec.get('control_lost')} / {rec.get('control_extra')})")
    checks.append(("every injected failure recovered", recovered == len(injections),
                   f"{recovered}/{len(injections)} cut over within 120 s"))


async def _amain(args: argparse.Namespace) -> int:
    pcm, sample_rate = _load_audio(args)
    if args.send_wav and args.audio_format == "pcm":
        args.audio_format = "wav"
    audio = _build_audio(args, pcm, sample_rate)
    cloud_key = os.environ.get("DEEPGRAM_API_KEY") if args.cloud else None
    if args.cloud and not cloud_key:
        raise SystemExit("--cloud needs DEEPGRAM_API_KEY")
    endpoint = args.endpoint or "cloud"
    handoff_cfg = SageMakerConfig(
        endpoint_name=endpoint,
        region=args.region,
        max_stream_duration=args.max_stream_duration,
        handoff_agreement=args.agreement,
        handoff_max_overlap=args.max_overlap,
        handoff_preroll=args.preroll,
    )
    base_cfg = SageMakerConfig(endpoint_name=endpoint, region=args.region, stream_handoff=False)
    factory = _Factory(handoff_cfg, base_cfg, cloud_key)
    client = AsyncDeepgramClient(api_key=cloud_key or "unused", transport_factory=factory)

    capture = _LogCapture()
    log = logging.getLogger("deepgram_sagemaker")
    log.addHandler(capture)
    log.setLevel(logging.INFO)

    handoff = Run("handoff")
    base = None if args.no_baseline else Run("baseline")
    control = None if (args.no_baseline or args.no_control) else Run("baseline2")
    print(f"streaming {audio.seconds:.1f}s of audio as {audio.label} in {len(audio.messages)} messages "
          f"at {args.speed}x; api={args.api} model={args.model} diarize={args.diarize} "
          f"max_stream_duration={args.max_stream_duration}s agreement={args.agreement}s "
          f"max_overlap={args.max_overlap}s target={'cloud' if args.cloud else endpoint}")
    start_at = time.monotonic() + 4.0
    # The factory reads ``mode`` when the SDK opens the connection; open them
    # one after the other so each gets the right transport. All runs start
    # sending at ``start_at``.
    runs: list[tuple[str, Run]] = [("handoff", handoff)]
    if base is not None:
        runs.append(("baseline", base))
    if control is not None:
        runs.append(("baseline", control))
    tasks = []
    for mode, run in runs:
        tasks.append(asyncio.create_task(_stream(client, factory, mode, run, args, audio, start_at)))
        await asyncio.sleep(1.0)
    await asyncio.gather(*tasks)
    reference = Path(args.reference).read_text() if args.reference else None
    return _report(args, handoff, base, capture.lines, reference, len(pcm) / (2 * sample_rate), handoff_cfg,
                   factory.taps, control, capture.times, factory.injections)


def _load_audio(args: argparse.Namespace) -> tuple[bytes, int]:
    """16-bit mono PCM and its sample rate. Multi-channel input is mixed down
    (Flux STT takes mono). Without --file, the public sample is used and
    looped to --min-seconds."""
    path = args.file
    if not path:
        if not SAMPLE_CACHE.exists():
            SAMPLE_CACHE.parent.mkdir(parents=True, exist_ok=True)
            print(f"downloading {SAMPLE_URL}")
            tmp = SAMPLE_CACHE.with_suffix(".part")
            urllib.request.urlretrieve(SAMPLE_URL, tmp)
            tmp.rename(SAMPLE_CACHE)
        path = str(SAMPLE_CACHE)
    with wave.open(path, "rb") as wf:
        if wf.getsampwidth() != 2:
            raise SystemExit("WAV must be 16-bit PCM")
        sample_rate, channels = wf.getframerate(), wf.getnchannels()
        data = wf.readframes(wf.getnframes())
    if channels > 1:
        samples = array("h", data)
        mono = array("h", (sum(samples[i:i + channels]) // channels for i in range(0, len(samples), channels)))
        data = mono.tobytes()
    if not args.file and args.min_seconds:
        need = int(args.min_seconds * sample_rate) * 2
        data = (data * (need // len(data) + 1))[:need]
    if args.seconds:
        data = data[: int(args.seconds * sample_rate) * 2]
    return data, sample_rate


def _wav_header(sample_rate: int, channels: int) -> bytes:
    import struct

    return (b"RIFF" + struct.pack("<I", 0xFFFFFFFF) + b"WAVE" + b"fmt "
            + struct.pack("<IHHIIHH", 16, 1, channels, sample_rate, sample_rate * 2 * channels, 2 * channels, 16)
            + b"data" + struct.pack("<I", 0xFFFFFFFF))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("endpoint", nargs="?", help="SageMaker endpoint name (omit with --cloud)")
    p.add_argument("--region", default="us-east-2")
    p.add_argument("--file", help="16-bit PCM WAV file (default: download a public two-speaker sample)")
    p.add_argument("--min-seconds", type=float, default=240.0,
                   help="loop the default sample to at least this long (ignored with --file)")
    p.add_argument("--seconds", type=float, default=0.0, help="stream only the first N seconds")
    p.add_argument("--api", choices=["listen-v1", "listen-v2"], default=None,
                   help="default: listen-v2 for flux-* models, else listen-v1")
    p.add_argument("--max-wer-vs-baseline", type=float, default=DEFAULT_MAX_WER_VS_BASELINE)
    p.add_argument("--model", default="nova-3")
    p.add_argument("--language", default="en")
    p.add_argument("--diarize", action="store_true")
    p.add_argument("--max-stream-duration", type=float, default=90.0,
                   help="stream age by which a handoff is done (test-sized; the library default is 1500)")
    p.add_argument("--agreement", type=float, default=15.0,
                   help="seconds the streams must agree before the cut (handoff_agreement)")
    p.add_argument("--max-overlap", type=float, default=40.0,
                   help="seconds of overlap after which the cut is forced (handoff_max_overlap)")
    p.add_argument("--min-speaker-consistency", type=float, default=0.9,
                   help="with --diarize: minimum share of aligned words whose labels match the baseline")
    p.add_argument("--preroll", type=float, default=5.0)
    p.add_argument("--speed", type=float, default=1.0, help="pacing multiplier (1.0 = real time)")
    p.add_argument("--send-wav", action="store_true", help="same as --audio-format wav")
    p.add_argument("--audio-format", default="pcm", choices=["pcm", "wav", *FORMATS],
                   help="how to send the audio: raw linear16 (default), WAV, or encoded with ffmpeg; "
                        "containers are sent without encoding parameters, raw-opus as one packet per message")
    p.add_argument("--ffmpeg", help="ffmpeg binary for --audio-format (default: ffmpeg on PATH)")
    p.add_argument("--no-baseline", action="store_true")
    p.add_argument("--no-control", action="store_true",
                   help="skip the second single-stream run (baseline2) that measures the nondeterminism floor")
    p.add_argument("--reference", help="reference transcript text file")
    p.add_argument("--cloud", action="store_true", help="use the hosted Deepgram API instead of SageMaker")
    p.add_argument("--inject-failure", type=_parse_injections, default=[],
                   help="make the primary stream fail at these session seconds, e.g. 45:none,130:open (none: "
                        "only while no next stream is open; open: only while one is; any: at once)")
    p.add_argument("--out", help="write words and logs as JSON")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    if not args.endpoint and not args.cloud:
        p.error("endpoint is required unless --cloud is given")
    if args.api is None:
        args.api = "listen-v2" if args.model.startswith("flux") else "listen-v1"
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return asyncio.run(_amain(args))


if __name__ == "__main__":
    sys.exit(main())
