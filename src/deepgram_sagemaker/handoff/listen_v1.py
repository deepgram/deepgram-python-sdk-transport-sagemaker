"""Handoff strategy for live speech-to-text (``v1/listen``, e.g. Nova-3).

During the overlap the old stream (A) stays primary and the new stream (B)
is transcribed silently:

* Each final result from A is an anchor *candidate* at its end time ``T``,
  once B has transcribed at least ``handoff_overlap`` seconds before ``T``.
  While a candidate is checked, A's later messages are held back (finals,
  utterance and speech events) or dropped (interim results).
* The check waits until B's final results reach ``T``. A's recent words and
  B's words are aligned by text and time (:func:`.words.align`). The
  candidate is accepted when A's last words before ``T`` are found in B and,
  in strict mode, B has a pause after the matched word (a natural boundary).
* On acceptance, B's speaker labels are mapped onto the labels the
  application has seen (aligned word pairs vote), A's held messages are
  dropped, and B's buffered results after the matched word are emitted.
  From then on B is primary: its timestamps are shifted by its audio offset,
  its speaker labels are mapped, and A is drained and closed.

Strict mode relaxes near the deadline (the last word only needs to match),
and at the deadline any boundary is accepted (forced cut, deduplicated by
time and text). If A ends while B is open, B takes over at once.
"""

from __future__ import annotations

from typing import Any

from ..transport import logger
from .strategy import CutoverInfo, HandoffHost, HandoffStrategy, Mode, Role, StreamInfo, dumps, parse, r6
from .words import SpeakerMap, SpeakerRegistry, Word, align, normalize, vote_speakers

# How long A's messages may be held while B catches up (seconds, wall clock).
PENDING_TIMEOUT = 4.0
# Pause B must have after the matched word for a strict anchor (seconds).
MIN_GAP = 0.25
# Emitted words kept for alignment (seconds of audio).
HISTORY_SECONDS = 180.0
# Words in the first moments of B's audio are ignored for alignment: B may
# start in the middle of a word.
EDGE_SECONDS = 0.3

_WAIT, _REJECT, _CONFIRM = "wait", "reject", "confirm"


def _truthy(value: str | None) -> bool:
    return (value or "").lower() in ("true", "1", "yes")


class ListenV1Strategy(HandoffStrategy):
    def __init__(self, host: HandoffHost, params: dict[str, str]) -> None:
        super().__init__(host, params)
        self.diarize = _truthy(params.get("diarize"))
        self.registry = SpeakerRegistry()
        self.committed_end = 0.0  # end of the last final result emitted
        self.last_word_end = 0.0  # end of the last final word emitted
        self.recent: list[Word] = []  # emitted final words, global time and speakers
        self.request_ids: dict[int, str] = {}
        self.metadata: dict[int, dict[str, Any]] = {}
        self.mode = Mode.STRICT
        self._reset_handoff()

    def unsupported_reason(self) -> str | None:
        if _truthy(self.params.get("multichannel")):
            return "multichannel=true is not supported"
        return None

    def _reset_handoff(self) -> None:
        self.old: StreamInfo | None = None
        self.new: StreamInfo | None = None
        self.b_msgs: list[dict[str, Any]] = []
        self.b_words: list[Word] = []
        self.b_coverage = 0.0
        self.held: list[dict[str, Any]] = []
        self.pending: float | None = None
        self.pending_since = 0.0

    # ------------------------------------------------------------------
    # Stream lifecycle

    def _speakers(self, stream: StreamInfo) -> SpeakerMap:
        spk = stream.state.get("speakers")
        if spk is None:
            spk = SpeakerMap(self.registry, identity=stream.index == 0)
            stream.state["speakers"] = spk
        return spk

    def begin(self, old: StreamInfo, new: StreamInfo) -> None:
        self._reset_handoff()
        self.old, self.new = old, new
        self.mode = Mode.STRICT

    def abort(self, new: StreamInfo) -> None:
        old, held = self.old, self.held
        self._reset_handoff()
        if old is not None:
            for msg in held:
                self._emit_primary(old, msg)

    def evaluate(self, mode: Mode) -> None:
        self.mode = mode
        self._evaluate()

    def emergency(self) -> None:
        if self.new is None or self.old is None:
            return
        old = self.old
        held, self.held = self.held, []
        self.pending = None
        for msg in held:
            self._emit_primary(old, msg)
        self._cut(self._plan(self.committed_end, Mode.FORCED), "primary stream ended")

    # ------------------------------------------------------------------
    # Messages

    def on_message(self, stream: StreamInfo, text: str) -> None:
        msg = parse(text)
        if msg is None:
            if stream.role is Role.PRIMARY:
                self.host.emit(text)
            return
        if self.take_ack(stream, msg):
            return
        msg_type = msg.get("type")
        if msg_type == "Results":
            rid = (msg.get("metadata") or {}).get("request_id")
            if isinstance(rid, str):
                self.request_ids.setdefault(stream.index, rid)
        if stream.role is Role.PRIMARY:
            if self.new is not None and self.pending is not None:
                if not (msg_type == "Results" and not msg.get("is_final")):
                    self.held.append(msg)
                self._evaluate()
                return
            self._emit_primary(stream, msg, text)
            if self.new is not None and msg_type == "Results" and msg.get("is_final"):
                self._consider()
                self._evaluate()
        elif stream.role is Role.CANDIDATE:
            self._on_candidate(stream, msg)
        elif msg_type == "Metadata":
            self.metadata[stream.index] = msg

    def _on_candidate(self, stream: StreamInfo, msg: dict[str, Any]) -> None:
        msg_type = msg.get("type")
        if msg_type == "Results":
            if not msg.get("is_final"):
                return
            _shift(msg, stream.offset)
            self.b_msgs.append(msg)
            self.b_words.extend(_words(msg))
            self.b_coverage = max(self.b_coverage, _end(msg))
        elif msg_type in ("UtteranceEnd", "SpeechStarted"):
            _shift(msg, stream.offset)
            self.b_msgs.append(msg)
        elif msg_type == "Metadata":
            self.metadata[stream.index] = msg
        elif msg_type == "Error":
            logger.warning("stream handoff: stream %d returned an error: %s", stream.index, msg.get("description"))
        self._evaluate()

    # ------------------------------------------------------------------
    # Emission

    def _emit_primary(self, stream: StreamInfo, msg: dict[str, Any], text: str | None = None) -> None:
        if stream.index > 0:
            _shift(msg, stream.offset)
            text = None
        self._finish_emit(stream, msg, text)

    def _finish_emit(self, stream: StreamInfo, msg: dict[str, Any], text: str | None) -> None:
        msg_type = msg.get("type")
        if msg_type == "Results":
            spk = self._speakers(stream)
            changed = False
            for alt in _alternatives(msg):
                for w in alt.get("words") or []:
                    if isinstance(w.get("speaker"), int):
                        g = spk(w["speaker"])
                        if g != w["speaker"]:
                            w["speaker"] = g
                            changed = True
            if stream.index > 0:
                changed |= self._guard(msg)
            if changed:
                text = None
            if msg.get("is_final"):
                self.committed_end = max(self.committed_end, _end(msg))
                for w in _words(msg):
                    self.recent.append(w)
                    self.last_word_end = max(self.last_word_end, w.end)
                horizon = self.committed_end - HISTORY_SECONDS
                if self.recent and self.recent[0].end < horizon:
                    self.recent = [w for w in self.recent if w.end >= horizon]
        elif msg_type == "Metadata":
            self.metadata[stream.index] = msg
            if self.handoffs > 0:
                msg = self._session_metadata(stream, msg)
                text = None
        self.host.emit(text if text is not None else dumps(msg))

    def _guard(self, msg: dict[str, Any]) -> bool:
        """Keep the timeline monotonic: drop words centred before the end of
        the last final word emitted, and start finals at the committed end."""
        changed = False
        for alt in _alternatives(msg):
            words = alt.get("words") or []
            kept = [w for w in words if (w["start"] + w["end"]) / 2 >= self.last_word_end]
            if len(kept) != len(words):
                alt["words"] = kept
                alt["transcript"] = _transcript(kept)
                changed = True
        if msg.get("is_final") and float(msg.get("start", 0.0)) < self.committed_end:
            end = _end(msg)
            msg["start"] = r6(self.committed_end)
            msg["duration"] = r6(max(0.0, end - self.committed_end))
            changed = True
        return changed

    def _session_metadata(self, stream: StreamInfo, msg: dict[str, Any]) -> dict[str, Any]:
        out = dict(msg)
        first = self.metadata.get(0)
        if first is not None:
            for key in ("request_id", "created", "transaction_key"):
                if key in first:
                    out[key] = first[key]
        elif 0 in self.request_ids:
            out["request_id"] = self.request_ids[0]
        if isinstance(msg.get("duration"), (int, float)):
            out["duration"] = r6(stream.offset + msg["duration"])
        ids = dict(self.request_ids)
        for i, m in self.metadata.items():
            if isinstance(m.get("request_id"), str):
                ids[i] = m["request_id"]
        out["handoff"] = {"count": self.handoffs, "request_ids": [ids[i] for i in sorted(ids)]}
        return out

    # ------------------------------------------------------------------
    # Anchor search

    def _consider(self) -> None:
        if self.new is None or self.pending is not None:
            return
        anchor = self.committed_end
        if self.mode is Mode.FORCED or anchor >= self.new.offset + self.host.overlap:
            self.pending = anchor
            self.pending_since = self.host.now()

    def _evaluate(self) -> None:
        while self.new is not None and self.old is not None:
            if self.pending is None:
                while self.held and self.pending is None:
                    msg = self.held.pop(0)
                    self._emit_primary(self.old, msg)
                    if msg.get("type") == "Results" and msg.get("is_final"):
                        self._consider()
                if self.pending is None:
                    if self.mode is Mode.FORCED and self.b_coverage >= self.committed_end:
                        self._cut(self._plan(self.committed_end, Mode.FORCED), "forced at deadline")
                    return
            verdict, plan = self._check(self.pending)
            if verdict == _CONFIRM and plan is not None:
                self._cut(plan, f"anchor ({self.mode.value})")
                return
            if verdict == _WAIT:
                if self.host.now() - self.pending_since <= PENDING_TIMEOUT:
                    return
                logger.info("stream handoff: anchor %.3fs timed out waiting for stream %d", self.pending,
                            self.new.index)
            self.pending = None

    def _check(self, anchor: float) -> tuple[str, dict[str, Any] | None]:
        if self.b_coverage < anchor:
            return _WAIT, None
        plan = self._plan(anchor, self.mode)
        if plan is None:
            return _REJECT, None
        if plan.get("wait"):
            return _WAIT, None
        return _CONFIRM, plan

    def _plan(self, anchor: float, mode: Mode) -> dict[str, Any] | None:
        """Decide where B continues A. ``None`` rejects the anchor; a plan with
        ``wait`` asks for more of B's results first."""
        assert self.new is not None
        s = self.new.offset
        a_win = [w for w in self.recent if s + EDGE_SECONDS <= w.mid <= anchor]
        b_win = [w for w in self.b_words if w.mid >= s + EDGE_SECONDS]
        pairs = align(a_win, b_win)
        plan: dict[str, Any] = {"anchor": anchor, "pairs": pairs, "a_win": a_win, "b_win": b_win}
        if not a_win:
            # Silence before the anchor: cut there unless B has a word across it.
            straddles = any(w.start < anchor - 0.02 and w.end > anchor + 0.02 for w in self.b_words)
            if straddles and mode is not Mode.FORCED:
                return None
            plan["cut_mid"] = max(anchor, self.last_word_end)
            return plan
        matched = dict(pairs)
        n = len(a_win)
        if n - 1 in matched:
            j = matched[n - 1]
            if mode is Mode.STRICT:
                tail = range(max(0, n - 3), n)
                if sum(1 for i in tail if i in matched) < min(2, n) or len(pairs) < 0.5 * n:
                    return None
                if j + 1 < len(b_win):
                    gap = b_win[j + 1].start - b_win[j].end
                else:
                    gap = self.b_coverage - b_win[j].end
                    if gap < MIN_GAP:
                        plan["wait"] = True
                        return plan
                if gap < MIN_GAP:
                    return None
            plan["cut_mid"] = b_win[j].mid
            return plan
        if mode is Mode.STRICT:
            return None
        # Boundary words not matched: cut by time after A's last word, and
        # drop a leading repeat of that word.
        a_last = a_win[-1]
        cut = self.last_word_end
        after = [w for w in self.b_words if w.mid > cut]
        if after and after[0].text == a_last.text and abs(after[0].mid - a_last.mid) <= 0.6:
            cut = after[0].mid
        plan["cut_mid"] = cut
        plan["time_cut"] = True
        return plan

    def _cut(self, plan: dict[str, Any] | None, reason: str) -> None:
        new = self.new
        assert new is not None and plan is not None
        pairs, a_win, b_win = plan["pairs"], plan["a_win"], plan["b_win"]
        mapping = vote_speakers(a_win, b_win, pairs) if self.diarize else {}
        spk = SpeakerMap(self.registry, mapping)
        new.state["speakers"] = spk
        dropped_old = sum(len(_words(m)) for m in self.held if m.get("type") == "Results")
        cut_mid, anchor = plan["cut_mid"], plan["anchor"]
        dropped_new = sum(1 for w in self.b_words if w.mid <= cut_mid)
        out: list[dict[str, Any]] = []
        for msg in self.b_msgs:
            msg_type = msg.get("type")
            if msg_type == "Results":
                for alt in _alternatives(msg):
                    words = alt.get("words") or []
                    kept = [w for w in words if (w["start"] + w["end"]) / 2 > cut_mid]
                    if len(kept) != len(words):
                        alt["words"] = kept
                        alt["transcript"] = _transcript(kept)
                if not _words_raw(msg) and _end(msg) <= max(anchor, self.committed_end) + 0.01:
                    continue
                out.append(msg)
            elif msg_type == "UtteranceEnd":
                if msg.get("last_word_end", 0.0) > cut_mid:
                    out.append(msg)
            elif msg_type == "SpeechStarted":
                if msg.get("timestamp", 0.0) >= anchor:
                    out.append(msg)
        self._reset_handoff()
        self.handoffs += 1
        info = CutoverInfo(
            anchor=r6(anchor),
            reason=reason + (" (time cut)" if plan.get("time_cut") else ""),
            matched_words=len(pairs),
            compared_words=len(a_win),
            speaker_map=spk.mapping if self.diarize else None,
            dropped_old=dropped_old,
            dropped_new=dropped_new,
        )
        for msg in out:
            self._finish_emit(new, msg, None)
        self.host.cutover(info)


def _alternatives(msg: dict[str, Any]) -> list[dict[str, Any]]:
    channel = msg.get("channel") or {}
    alts = channel.get("alternatives") if isinstance(channel, dict) else None
    return alts if isinstance(alts, list) else []


def _words_raw(msg: dict[str, Any]) -> list[dict[str, Any]]:
    alts = _alternatives(msg)
    return list(alts[0].get("words") or []) if alts else []


def _words(msg: dict[str, Any]) -> list[Word]:
    return [
        Word(normalize(w.get("word")), float(w["start"]), float(w["end"]), w.get("speaker"))
        for w in _words_raw(msg)
        if "start" in w and "end" in w
    ]


def _end(msg: dict[str, Any]) -> float:
    return float(msg.get("start", 0.0)) + float(msg.get("duration", 0.0))


def _transcript(words: list[dict[str, Any]]) -> str:
    return " ".join(str(w.get("punctuated_word") or w.get("word") or "") for w in words).strip()


def _shift(msg: dict[str, Any], offset: float) -> None:
    """Move a message from a stream's own timeline onto the session timeline."""
    if not offset:
        return
    msg_type = msg.get("type")
    if msg_type == "Results":
        msg["start"] = r6(float(msg.get("start", 0.0)) + offset)
        for alt in _alternatives(msg):
            for w in alt.get("words") or []:
                for key in ("start", "end"):
                    if isinstance(w.get(key), (int, float)):
                        w[key] = r6(w[key] + offset)
    elif msg_type == "UtteranceEnd":
        if isinstance(msg.get("last_word_end"), (int, float)):
            msg["last_word_end"] = r6(msg["last_word_end"] + offset)
    elif msg_type == "SpeechStarted":
        if isinstance(msg.get("timestamp"), (int, float)):
            msg["timestamp"] = r6(msg["timestamp"] + offset)
