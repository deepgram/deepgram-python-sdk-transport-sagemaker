"""Live test for stream handoff.

Streams one WAV file at real-time pace through ``AsyncDeepgramClient`` twice
at the same time: once through the handoff transport with a short
``max_stream_duration`` (so it hands off every N seconds), and once through a
single stream with handoff disabled (the baseline). Then it compares them:

* number of handoffs, the anchor of each, and the speaker map (from the log);
* WER of the handoff transcript against the baseline (and against a
  reference transcript, if given), for the whole file and for +-5 s around
  each anchor;
* boundary checks at each anchor: timestamps never go backwards, no word is
  repeated across the anchor, and no gap opens that the baseline does not
  have;
* for ``diarize=true``, how often the handoff speaker labels agree with the
  baseline labels under one fixed label mapping, before and after each
  anchor.

Usage (SageMaker endpoint)::

    # Nova-3, with diarization; downloads a public two-speaker sample when
    # --file is omitted and loops it to --min-seconds.
    python -m loadtest.handoff my-endpoint --region us-east-2 \\
        --model nova-3 --language en --diarize --max-stream-duration 60

    # Flux STT (v2/listen is selected from the model name)
    python -m loadtest.handoff my-flux-endpoint --region us-east-2 \\
        --model flux-general-en --max-stream-duration 60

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
from typing import Any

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
            self.handoff = HandoffTransport(self.handoff_cfg, path, qs, inner_factory=inner)
            return self.handoff
        if inner is not None:
            return _CloudPlain(inner(qs))
        return SageMakerTransport(self.base_cfg, path, qs)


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

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


def _collect(run: Run, msg: Any, api: str) -> None:
    if isinstance(msg, (bytes, bytearray)):
        return
    data = json.loads(msg) if isinstance(msg, str) else msg
    t = data.get("type")
    run.other[t] = run.other.get(t, 0) + 1
    if t == "Results" and data.get("is_final"):
        alt = data["channel"]["alternatives"][0]
        run.final_starts.append((data["start"], data["start"] + data["duration"]))
        for w in alt.get("words") or []:
            run.words.append(W(w.get("punctuated_word") or w["word"], w["start"], w["end"], w.get("speaker")))
    elif t == "TurnInfo":
        run.turn_indices.append(data["turn_index"])
        if data.get("event") == "EndOfTurn":
            run.turns.append((data["turn_index"], data.get("transcript", "")))
            for w in data.get("words") or []:
                run.words.append(W(w["word"], w.get("start") or 0.0, w.get("end") or 0.0, None))
    elif t == "Metadata":
        run.metadata.append(data)
    elif t in ("Error",):
        run.errors.append(json.dumps(data))


async def _stream(client: AsyncDeepgramClient, factory: _Factory, mode: str, run: Run, args: argparse.Namespace,
                  pcm: bytes, header: bytes, fmt: tuple[int, int], start_at: float) -> None:
    try:
        await _stream_inner(client, factory, mode, run, args, pcm, header, fmt, start_at)
    except Exception as exc:  # noqa: BLE001 -- reported in the summary
        run.errors.append(f"{type(exc).__name__}: {exc}")


async def _stream_inner(client: AsyncDeepgramClient, factory: _Factory, mode: str, run: Run,
                        args: argparse.Namespace, pcm: bytes, header: bytes, fmt: tuple[int, int],
                        start_at: float) -> None:
    sample_rate, channels = fmt
    opts: dict[str, Any] = {"model": args.model}
    if not args.send_wav:
        opts.update(encoding="linear16", sample_rate=str(sample_rate))
        if args.api == "listen-v1":
            opts["channels"] = str(channels)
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
        bytes_per_chunk = int(sample_rate * CHUNK_SECONDS) * 2 * channels
        await asyncio.sleep(max(0.0, start_at - time.monotonic()))
        t0 = time.monotonic()
        if args.send_wav:
            await conn.send_media(header)
        n = 0
        for i in range(0, len(pcm), bytes_per_chunk):
            await conn.send_media(pcm[i:i + bytes_per_chunk])
            n += 1
            delay = t0 + n * CHUNK_SECONDS / args.speed - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
        await conn.send_close_stream()
        try:
            await asyncio.wait_for(rtask, timeout=60)
        except asyncio.TimeoutError:
            run.errors.append("timed out waiting for the stream to finish")
        except Exception as exc:  # noqa: BLE001
            run.errors.append(f"{type(exc).__name__}: {exc}")


def _norm(text: str) -> str:
    out = normalize_words(text)
    return out[0] if out else ""


def _window(words: list[W], lo: float, hi: float) -> list[W]:
    return [w for w in words if lo <= (w.start + w.end) / 2 < hi]


def _wer_words(ref: list[W], hyp: list[W]) -> tuple[int, int]:
    r = [_norm(w.text) for w in ref]
    h = [_norm(w.text) for w in hyp]
    return edit_distance(r, h), len(r)


def _speaker_agreement(base: list[W], hyp: list[W], lo: float, hi: float, mapping: dict[int, int]) -> tuple[int, int]:
    """Words in [lo, hi) whose handoff label equals mapping[baseline label]."""
    agree = total = 0
    bi = {round((w.start + w.end) / 2, 1): w for w in _window(base, lo, hi)}
    for w in _window(hyp, lo, hi):
        if w.speaker is None:
            continue
        for d in (0.0, -0.1, 0.1, -0.2, 0.2):
            b = bi.get(round((w.start + w.end) / 2 + d, 1))
            if b is not None and _norm(b.text) == _norm(w.text) and b.speaker is not None:
                total += 1
                agree += int(mapping.get(b.speaker) == w.speaker)
                break
    return agree, total


def _best_label_mapping(base: list[W], hyp: list[W]) -> dict[int, int]:
    from collections import Counter

    votes: Counter[tuple[int, int]] = Counter()
    bi = {round((w.start + w.end) / 2, 1): w for w in base}
    for w in hyp:
        b = bi.get(round((w.start + w.end) / 2, 1))
        if b is not None and b.speaker is not None and w.speaker is not None and _norm(b.text) == _norm(w.text):
            votes[(b.speaker, w.speaker)] += 1
    mapping: dict[int, int] = {}
    used: set[int] = set()
    for (bs, hs), _ in votes.most_common():
        if bs not in mapping and hs not in used:
            mapping[bs] = hs
            used.add(hs)
    return mapping


def _expected_handoffs(audio_seconds: float, cfg: SageMakerConfig) -> int:
    """Lower bound on handoffs for a real-time run (each stream opens its
    successor at ``max_stream_duration - window`` of age)."""
    # Stream k opens its successor at age ``open_at`` and must have handed
    # off by age ``max_stream_duration``; allow 10 s of slack for the forced cut.
    open_at = cfg.max_stream_duration - cfg.effective_handoff_window
    slack = 10.0
    if audio_seconds < cfg.max_stream_duration + slack:
        return 0
    return 1 + int((audio_seconds - cfg.max_stream_duration - slack) // open_at)


def _report(args: argparse.Namespace, handoff: Run, base: Run | None, logs: list[str], reference: str | None,
            audio_seconds: float, cfg: SageMakerConfig) -> int:
    print("=" * 78)
    handoff_lines = [line for line in logs if line.startswith("handoff #")]
    anchors = [float(m.group(1)) for line in handoff_lines for m in [re.search(r"anchor=([\d.]+)s", line)] if m]
    print(f"handoffs: {len(handoff_lines)}")
    for line in handoff_lines:
        print("  " + line)
    notes = [line for line in logs if any(k in line for k in ("abandoning", "timed out", "disabled", "unexpectedly",
                                                                "failed", "did not finish"))]
    for line in notes:
        print("  note: " + line)
    print(f"handoff run: {len(handoff.words)} words, messages={handoff.other}, errors={handoff.errors}")
    if base is not None:
        print(f"baseline run: {len(base.words)} words, messages={base.other}, errors={base.errors}")

    checks: list[tuple[str, bool, str]] = []
    warns: list[str] = []

    want = _expected_handoffs(audio_seconds, cfg)
    checks.append(("handoff count", len(handoff_lines) >= want, f"{len(handoff_lines)} (expected >= {want})"))
    checks.append(("no session errors", not handoff.errors, "; ".join(handoff.errors) or "none"))

    back = sum(1 for a, b in zip(handoff.words, handoff.words[1:]) if b.start < a.start - 1e-6)
    seg_back = sum(1 for a, b in zip(handoff.final_starts, handoff.final_starts[1:]) if b[0] < a[1] - 1e-3)
    checks.append(("timestamps monotonic", back + seg_back == 0,
                   f"{back} word start regressions, {seg_back} final segments before previous end"))
    if args.api == "listen-v2":
        tb = sum(1 for a, b in zip(handoff.turn_indices, handoff.turn_indices[1:]) if b < a)
        ends = [t for t, _ in handoff.turns]
        dup = len(ends) - len(set(ends))
        gaps = sum(1 for a, b in zip(ends, ends[1:]) if b != a + 1)
        checks.append(("turn_index monotonic, one EndOfTurn per turn", tb + dup + gaps == 0,
                       f"{tb} regressions, {dup} duplicate EndOfTurn, {gaps} skipped indices; {len(ends)} turns"
                       + (f" (baseline {len(base.turns)})" if base else "")))

    if base is not None:
        if base.errors:
            warns.append(f"baseline run had errors ({'; '.join(base.errors)}); WER vs baseline covers only "
                         f"what it returned")
        wer = compute_wer(base.transcript, handoff.transcript)
        ok = wer is not None and (wer <= args.max_wer_vs_baseline or bool(base.errors))
        checks.append(("WER vs single-stream baseline", ok,
                       f"{wer:.4f} (limit {args.max_wer_vs_baseline})" if wer is not None else "n/a"))
    if reference:
        for run in [handoff] + ([base] if base else []):
            wer = compute_wer(reference, run.transcript)
            print(f"WER {run.label} vs reference: {wer:.4f}" if wer is not None else f"WER {run.label}: n/a")

    mapping = _best_label_mapping(base.words, handoff.words) if (base and args.diarize) else {}
    dup_total = 0
    for i, t in enumerate(anchors, 1):
        print(f"-- anchor {i} at {t:.3f}s")
        fmt_w = lambda ws: " ".join(  # noqa: E731
            f"{w.text}[{w.start:.2f}{'' if w.speaker is None else ' s%d' % w.speaker}]" for w in ws)
        print("   handoff : " + fmt_w(_window(handoff.words, t - 3, t + 3)))
        if base is not None:
            print("   baseline: " + fmt_w(_window(base.words, t - 3, t + 3)))
            errs, n = _wer_words(_window(base.words, t - 5, t + 5), _window(handoff.words, t - 5, t + 5))
            print(f"   local word errors +-5 s vs baseline: {errs}/{n}")
        before = _window(handoff.words, t - 2, t)
        after = _window(handoff.words, t, t + 2)
        dups = [(a.text, b.text) for a in before[-2:] for b in after[:2]
                if _norm(a.text) == _norm(b.text) and abs(b.start - a.start) < 1.0]
        dup_total += len(dups)
        prev = [w for w in handoff.words if w.end <= t + 0.5]
        nxt = [w for w in handoff.words if prev and w.start >= prev[-1].end - 1e-6]
        if prev and nxt and base is not None:
            missing = [w for w in base.words if prev[-1].end + 0.05 < (w.start + w.end) / 2 < nxt[0].start - 0.05]
            print(f"   gap at anchor {nxt[0].start - prev[-1].end:.2f}s; baseline words inside it: "
                  f"{[w.text for w in missing] or 'none'}; repeated words: {dups or 'none'}")
            if missing:
                warns.append(f"anchor {t:.2f}s: baseline has {len(missing)} word(s) inside the handoff gap")
        if args.diarize and base is not None:
            a1, n1 = _speaker_agreement(base.words, handoff.words, t - 20, t, mapping)
            a2, n2 = _speaker_agreement(base.words, handoff.words, t, t + 20, mapping)
            print(f"   speaker agreement with baseline (one fixed label mapping): before {a1}/{n1}, after {a2}/{n2}")
            if n1 and n2 and a2 / n2 < a1 / n1 - 0.2:
                warns.append(f"anchor {t:.2f}s: speaker agreement drops from {a1}/{n1} to {a2}/{n2}")
    checks.append(("no repeated words across anchors", dup_total == 0, f"{dup_total} repeats"))
    if args.diarize:
        maps = [line.split("speaker_map=")[1] for line in handoff_lines if "speaker_map=" in line]
        print(f"speaker maps per handoff (new stream label -> session label): {maps}")
        if base is not None:
            print(f"baseline -> handoff label mapping used for agreement: {mapping}")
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
            "logs": logs,
        }, indent=1))

    print("=" * 78)
    for name, ok, detail in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    for w in warns:
        print(f"WARN  {w}")
    passed = all(ok for _, ok, _ in checks)
    print(f"RESULT: {'PASS' if passed else 'FAIL'} ({len(handoff_lines)} handoffs, {audio_seconds:.0f}s audio, "
          f"api={args.api}, model={args.model}, diarize={args.diarize})")
    return 0 if passed else 1


async def _amain(args: argparse.Namespace) -> int:
    pcm, sample_rate = _load_audio(args)
    channels = 1
    header = _wav_header(sample_rate, channels)

    cloud_key = os.environ.get("DEEPGRAM_API_KEY") if args.cloud else None
    if args.cloud and not cloud_key:
        raise SystemExit("--cloud needs DEEPGRAM_API_KEY")
    endpoint = args.endpoint or "cloud"
    handoff_cfg = SageMakerConfig(
        endpoint_name=endpoint,
        region=args.region,
        max_stream_duration=args.max_stream_duration,
        handoff_window=args.window,
        handoff_overlap=args.overlap,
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
    print(f"streaming {len(pcm) / (2 * channels * sample_rate):.1f}s of audio ({sample_rate} Hz, {channels} ch) "
          f"at {args.speed}x; api={args.api} model={args.model} diarize={args.diarize} "
          f"max_stream_duration={args.max_stream_duration}s target={'cloud' if args.cloud else endpoint}")
    start_at = time.monotonic() + 3.0
    tasks = [_stream(client, factory, "handoff", handoff, args, pcm, header, (sample_rate, channels), start_at)]
    if base is not None:
        # The factory reads ``mode`` when the SDK opens the connection; open
        # them one after the other so each gets the right transport.
        t1 = asyncio.create_task(tasks[0])
        await asyncio.sleep(1.0)
        t2 = asyncio.create_task(_stream(client, factory, "baseline", base, args, pcm, header,
                                         (sample_rate, channels), start_at))
        await asyncio.gather(t1, t2)
    else:
        await tasks[0]
    reference = Path(args.reference).read_text() if args.reference else None
    return _report(args, handoff, base, capture.lines, reference, len(pcm) / (2 * sample_rate), handoff_cfg)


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
    p.add_argument("--max-stream-duration", type=float, default=60.0)
    p.add_argument("--window", type=float, default=None)
    p.add_argument("--overlap", type=float, default=10.0)
    p.add_argument("--preroll", type=float, default=5.0)
    p.add_argument("--speed", type=float, default=1.0, help="pacing multiplier (1.0 = real time)")
    p.add_argument("--send-wav", action="store_true", help="send the WAV header instead of raw parameters")
    p.add_argument("--no-baseline", action="store_true")
    p.add_argument("--reference", help="reference transcript text file")
    p.add_argument("--cloud", action="store_true", help="use the hosted Deepgram API instead of SageMaker")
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
