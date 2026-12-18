"""Scripted fake streams for the handoff tests.

A fake engine receives audio bytes, works out where on the session timeline
its first byte lies (by finding those bytes in the session's audio "tape"),
and emits the messages a real engine would for a scripted list of words:
interim and final ``Results`` (v1) or ``TurnInfo`` turns (v2).
"""

from __future__ import annotations

import asyncio
import json
import random
from dataclasses import dataclass, field
from typing import Any

BPS = 32000  # 16 kHz mono linear16


@dataclass
class SW:
    """A scripted word on the global timeline."""

    text: str
    start: float
    end: float
    speaker: int = 0


def make_script(duration: float, seed: int = 1, speakers: int = 2, vocab: int = 25,
                new_speaker_at: float | None = None) -> list[SW]:
    """Sentences of 4-9 words (0.25-0.4 s each), 0.6-1.2 s pauses between
    sentences, speakers taking turns. A small vocabulary makes repeated words
    common, so alignment cannot rely on unique text."""
    rng = random.Random(seed)
    words = [f"w{i}" for i in range(vocab)]
    out: list[SW] = []
    t = 0.5
    spk = 0
    while t < duration - 1.0:
        n = rng.randint(4, 9)
        cur = spk
        if new_speaker_at is not None and t >= new_speaker_at and rng.random() < 0.5:
            cur = speakers
        for _ in range(n):
            d = rng.uniform(0.25, 0.4)
            if t + d > duration - 0.5:
                break
            out.append(SW(rng.choice(words), round(t, 3), round(t + d, 3), cur))
            t += d + rng.uniform(0.03, 0.08)
        t += rng.uniform(0.6, 1.2)
        spk = (spk + 1) % speakers
    return out


def make_tape(duration: float, seed: int = 7) -> bytes:
    rng = random.Random(seed)
    return bytes(rng.getrandbits(8) for _ in range(int(duration * BPS) + BPS))


@dataclass
class EngineOptions:
    speaker_perm: dict[int, int] = field(default_factory=dict)
    jitter: float = 0.0  # constant time shift of this stream's words
    final_every: float = 2.0  # seconds of local audio between final results
    interim_every: float = 0.5
    garble: bool = False  # emit different text than the script
    end_at: float | None = None  # return end-of-stream after this much local audio
    fail_at: float | None = None  # raise after this much local audio
    connect_error: Exception | None = None
    header_bytes: int = 0  # bytes to skip before audio (WAV header)


class FakeV1Engine:
    """Fake ``v1/listen`` stream."""

    def __init__(self, tape: bytes, script: list[SW], qs: str, opts: EngineOptions | None = None,
                 request_id: str = "req") -> None:
        self.tape, self.script, self.qs = tape, script, qs
        self.opts = opts or EngineOptions()
        self.request_id = request_id
        self.q: asyncio.Queue[Any] = asyncio.Queue()
        self.offset: float | None = None
        self.local_bytes = 0
        self.final_end = 0.0  # local
        self.next_final = self.opts.final_every
        self.next_interim = self.opts.interim_every
        self.sent: list[Any] = []
        self.closed = False
        self.ended = False
        self.connected = False
        self._skip = self.opts.header_bytes

    # transport protocol -----------------------------------------------
    async def connect(self) -> None:
        if self.opts.connect_error is not None:
            raise self.opts.connect_error
        self.connected = True

    async def send(self, data: Any) -> None:
        if self.closed:
            raise RuntimeError("closed")
        self.sent.append(data)
        if isinstance(data, (bytes, bytearray)):
            data = bytes(data)
            if self._skip:
                n = min(self._skip, len(data))
                self._skip -= n
                data = data[n:]
                if not data:
                    return
            if self.offset is None:
                idx = self.tape.find(data[:64])
                assert idx >= 0, "audio not found in tape"
                self.offset = idx / BPS
            self.local_bytes += len(data)
            self._advance()
            return
        msg = json.loads(data)
        t = msg.get("type")
        if t == "CloseStream":
            self._final(self._local_pos(), from_finalize=False)
            self._end_messages()
        elif t == "Finalize":
            self._final(self._local_pos(), from_finalize=True)
        elif t == "Configure":
            self.q.put_nowait(json.dumps({"type": "ConfigureSuccess", "request_id": self.request_id}))

    async def recv(self) -> Any:
        item = await self.q.get()
        if isinstance(item, BaseException):
            raise item
        return item

    async def close(self) -> None:
        self.closed = True
        if not self.ended:
            self.ended = True
            self.q.put_nowait(None)

    # engine behaviour ---------------------------------------------------
    def _local_pos(self) -> float:
        return self.local_bytes / BPS

    def _end_messages(self) -> None:
        if self.ended:
            return
        self.q.put_nowait(json.dumps({
            "type": "Metadata", "transaction_key": "deprecated", "request_id": self.request_id,
            "created": "2026-01-01T00:00:00Z", "duration": round(self._local_pos(), 6), "channels": 1,
        }))
        self.ended = True
        self.q.put_nowait(None)

    def _advance(self) -> None:
        pos = self._local_pos()
        if self.opts.fail_at is not None and pos >= self.opts.fail_at and not self.ended:
            self.ended = True
            self.q.put_nowait(ConnectionError("stream reset"))
            return
        if self.opts.end_at is not None and pos >= self.opts.end_at and not self.ended:
            self.ended = True
            self.q.put_nowait(None)
            return
        if self.ended:
            return
        while pos >= self.next_final:
            self._final(self.next_final)
            self.next_final += self.opts.final_every
        if pos >= self.next_interim:
            self._interim(pos)
            self.next_interim = pos + self.opts.interim_every

    def _heard(self) -> list[tuple[SW, float, float]]:
        assert self.offset is not None
        out = []
        for w in self.script:
            if w.start < self.offset:
                continue  # not heard from its start
            out.append((w, w.start - self.offset + self.opts.jitter, w.end - self.offset + self.opts.jitter))
        return out

    def _word(self, w: SW, s: float, e: float) -> dict[str, Any]:
        text = (w.text + "x") if self.opts.garble else w.text
        d = {"word": text, "start": round(s, 6), "end": round(e, 6), "confidence": 0.9, "punctuated_word": text}
        if "diarize=true" in self.qs:
            d["speaker"] = self.opts.speaker_perm.get(w.speaker, w.speaker)
        return d

    def _results(self, start: float, end: float, words: list[dict[str, Any]], is_final: bool,
                 from_finalize: bool = False) -> str:
        return json.dumps({
            "type": "Results", "channel_index": [0, 1], "duration": round(end - start, 6), "start": round(start, 6),
            "is_final": is_final, "speech_final": is_final, "from_finalize": from_finalize,
            "channel": {"alternatives": [{"transcript": " ".join(w["punctuated_word"] for w in words),
                                          "confidence": 0.9, "words": words}]},
            "metadata": {"request_id": self.request_id, "model_info": {"name": "m", "version": "1", "arch": "a"},
                         "model_uuid": "u"},
        })

    def _final(self, cut: float, from_finalize: bool = False) -> None:
        if self.offset is None or cut <= self.final_end:
            return
        heard = self._heard()
        # Never split a word: end the segment before a word that spans the cut.
        for _w, s, e in heard:
            if s < cut < e and not from_finalize:
                cut = s
                break
        words = [self._word(w, s, e) for w, s, e in heard if self.final_end <= (s + e) / 2 < cut and e <= cut + 1e-9]
        if cut <= self.final_end:
            return
        self.q.put_nowait(self._results(self.final_end, cut, words, True, from_finalize))
        self.final_end = cut

    def _interim(self, pos: float) -> None:
        if self.offset is None:
            return
        words = [self._word(w, s, e) for w, s, e in self._heard() if self.final_end <= (s + e) / 2 and e <= pos]
        self.q.put_nowait(self._results(self.final_end, pos, words, False))


class FakeClock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t
