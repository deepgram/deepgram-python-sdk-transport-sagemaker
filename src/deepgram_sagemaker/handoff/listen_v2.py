"""Handoff strategy for Flux STT (``v2/listen``).

Flux reports speech as numbered turns (``TurnInfo`` messages with
``StartOfTurn``, ``Update``, ``EagerEndOfTurn``, ``TurnResumed`` and
``EndOfTurn``). A turn is the natural unit to hand off at:

* The old stream (A) stays primary during the overlap. The words of the
  turns both streams have completed are aligned by text and time
  (:class:`.words.AgreementTracker`); silence where neither stream is in a
  turn counts as agreement. Any disagreement restarts the count.
* Once they have agreed for ``handoff_agreement`` seconds of audio, each
  ``EndOfTurn`` from A is an anchor candidate at A's last word ``E``. While it
  is checked, A's later messages are held back.
* The candidate is accepted when the agreement still holds at ``E``, B has
  finished a turn whose last word matches A's last word in text and time, and
  B is not inside a turn that began before ``E``.
* On acceptance, A's held messages are dropped. B's turns that ended before
  ``E`` are dropped; B's turn in progress (if it began after ``E``) and all
  later turns are emitted. Turn indexes continue from A's last turn, audio
  windows and word times are shifted onto the session timeline, and
  ``sequence_id`` keeps counting up. B's ``Connected`` message is hidden.

If the streams have not agreed after ``handoff_max_overlap`` seconds, the
next turn boundary is accepted on time alone; if A is still inside one turn
10 seconds later, or A ends while B is open, B takes over at once and B's
turn in progress continues A's open turn (its ``StartOfTurn`` becomes an
``Update``).
"""

from __future__ import annotations

from typing import Any

from ..transport import logger
from .strategy import CutoverInfo, HandoffHost, HandoffStrategy, Mode, Role, StreamInfo, dumps, parse, r6
from .words import MATCH_TOLERANCE as WORD_TOLERANCE
from .words import AgreementTracker, Word, normalize

PENDING_TIMEOUT = 4.0  # seconds of wall clock A's messages may be held
MATCH_TOLERANCE = 0.4  # seconds between A's and B's last word of a turn
HARD_CUT_AFTER = 10.0  # seconds past the deadline before cutting inside a turn
EDGE_SECONDS = 0.3
HISTORY_SECONDS = 180.0

_WAIT, _REJECT, _CONFIRM = "wait", "reject", "confirm"


class _Turn:
    __slots__ = ("msgs", "started", "ended", "words", "first_start", "last_end", "last_text", "window_start")

    def __init__(self) -> None:
        self.window_start: float | None = None
        self.msgs: list[dict[str, Any]] = []
        self.started = False
        self.ended = False
        self.words: list[tuple[str, float, float]] = []
        self.first_start: float | None = None
        self.last_end: float | None = None
        self.last_text = ""


class ListenV2Strategy(HandoffStrategy):
    def __init__(self, host: HandoffHost, params: dict[str, str]) -> None:
        super().__init__(host, params)
        self.last_seq: int | None = None
        self.renumber = False
        self.a_in_turn = False
        self.a_turn: int | None = None  # session index of A's current or last real turn
        self.a_last_end = 0.0  # session time of the last word of A's last finished turn
        self.a_last_text = ""
        self.mode = Mode.STRICT
        self.forced_since: float | None = None
        self.first_request_id: str | None = None
        self.recent: list[Word] = []  # words of A's completed turns, session time
        self.a_turn_start = 0.0  # session time A's open turn began
        self.a_window_end = 0.0  # latest audio_window_end emitted
        self._reset_handoff()

    def _reset_handoff(self) -> None:
        self.old: StreamInfo | None = None
        self.new: StreamInfo | None = None
        self.b_turns: dict[int, _Turn] = {}
        self.held: list[dict[str, Any]] = []
        self.pending: float | None = None
        self.pending_since = 0.0
        self.tracker: AgreementTracker | None = None
        self.b_window_end = 0.0

    # ------------------------------------------------------------------
    # Stream lifecycle

    def begin(self, old: StreamInfo, new: StreamInfo) -> None:
        self._reset_handoff()
        self.old, self.new = old, new
        self.mode = Mode.STRICT
        self.forced_since = None
        # Agreement counts only audio both streams got live, not the pre-roll.
        self.tracker = AgreementTracker(max(new.offset + EDGE_SECONDS, new.live_from))

    def abort(self, new: StreamInfo) -> None:
        old, held = self.old, self.held
        self._reset_handoff()
        if old is not None:
            for msg in held:
                self._emit_primary(old, msg)

    def evaluate(self, mode: Mode) -> None:
        self.mode = mode
        if mode is Mode.FORCED and self.forced_since is None:
            self.forced_since = self.host.now()
        self._evaluate()

    def emergency(self) -> None:
        if self.new is None or self.old is None:
            return
        old = self.old
        held, self.held = self.held, []
        self.pending = None
        for msg in held:
            self._emit_primary(old, msg)
        self._cut(self.a_last_end, "primary stream ended", continue_turn=self.a_in_turn)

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
        if stream.index == 0 and self.first_request_id is None and isinstance(msg.get("request_id"), str):
            self.first_request_id = msg["request_id"]
        if stream.role is Role.PRIMARY:
            if self.new is not None and self.pending is not None:
                self.held.append(msg)
                self._evaluate()
                return
            self._emit_primary(stream, msg, text)
            if self.new is not None and msg.get("type") == "TurnInfo":
                self._update_agreement()
                if msg.get("event") == "EndOfTurn":
                    self._consider()
                self._evaluate()
        elif stream.role is Role.CANDIDATE:
            self._on_candidate(stream, msg)

    def _on_candidate(self, stream: StreamInfo, msg: dict[str, Any]) -> None:
        msg_type = msg.get("type")
        if msg_type == "TurnInfo":
            _shift(msg, stream.offset)
            idx = msg.get("turn_index")
            if isinstance(idx, int):
                turn = self.b_turns.setdefault(idx, _Turn())
                turn.msgs.append(msg)
                if isinstance(msg.get("audio_window_end"), (int, float)):
                    self.b_window_end = max(self.b_window_end, msg["audio_window_end"])
                event = msg.get("event")
                if event == "StartOfTurn":
                    turn.started = True
                    if isinstance(msg.get("audio_window_start"), (int, float)):
                        turn.window_start = msg["audio_window_start"]
                if event == "EndOfTurn":
                    turn.started = turn.ended = True
                words = _words(msg)
                if words:
                    turn.started = True
                    turn.words = words
                    turn.first_start = words[0][1]
                    turn.last_end = words[-1][2]
                    turn.last_text = words[-1][0]
                    if turn.window_start is None:
                        turn.window_start = words[0][1]
            self._update_agreement()
        elif msg_type == "Error":
            logger.warning("stream handoff: stream %d returned an error: %s", stream.index, msg.get("description"))
        self._evaluate()

    # ------------------------------------------------------------------
    # Emission

    def _emit_primary(self, stream: StreamInfo, msg: dict[str, Any], text: str | None = None) -> None:
        if stream.index > 0:
            _shift(msg, stream.offset)
            text = None
            if msg.get("type") == "Connected":
                return
        self._finish_emit(stream, msg, text)

    def _finish_emit(self, stream: StreamInfo, msg: dict[str, Any], text: str | None) -> None:
        if stream.index > 0 and self.first_request_id is not None and "request_id" in msg:
            msg["request_id"] = self.first_request_id  # as in a single-stream session
            text = None
        if msg.get("type") == "TurnInfo" and stream.index > 0:
            idx = msg.get("turn_index")
            turn_map: dict[int, int] = stream.state.setdefault("turns", {})
            dropped: set[int] = stream.state.setdefault("dropped", set())
            if isinstance(idx, int):
                if idx in dropped:
                    return
                if idx not in turn_map:
                    base = self.a_turn if self.a_turn is not None else -1
                    used = max(turn_map.values(), default=base)
                    turn_map[idx] = max(base, used) + 1
                msg["turn_index"] = turn_map[idx]
                if msg.get("event") == "StartOfTurn" and idx in stream.state.get("continued", ()):
                    msg["event"] = "Update"  # continues a turn the application already saw start
        if msg.get("type") == "TurnInfo":
            event = msg.get("event")
            if isinstance(msg.get("audio_window_end"), (int, float)):
                self.a_window_end = max(self.a_window_end, msg["audio_window_end"])
            if event == "StartOfTurn" or (not self.a_in_turn and _words(msg) and event != "EndOfTurn"):
                if isinstance(msg.get("audio_window_start"), (int, float)):
                    self.a_turn_start = msg["audio_window_start"]
            if event in ("StartOfTurn", "EndOfTurn") or _words(msg):
                idx = msg.get("turn_index")
                if isinstance(idx, int):
                    self.a_turn = idx if self.a_turn is None else max(self.a_turn, idx)
                self.a_in_turn = event != "EndOfTurn"
            if event == "EndOfTurn":
                words = _words(msg)
                if words:
                    self.a_last_end = max(self.a_last_end, words[-1][2])
                    self.a_last_text = words[-1][0]
                    self.recent.extend(Word(t, st, en) for t, st, en in words)
                    horizon = self.a_last_end - HISTORY_SECONDS
                    if self.recent[0].end < horizon:
                        self.recent = [w for w in self.recent if w.end >= horizon]
        if isinstance(msg.get("sequence_id"), int):
            if self.renumber:
                msg["sequence_id"] = (self.last_seq if self.last_seq is not None else -1) + 1
                text = None
            self.last_seq = msg["sequence_id"]
        self.host.emit(text if text is not None else dumps(msg))

    # ------------------------------------------------------------------
    # Anchor search

    def _coverage(self) -> float:
        """Audio both streams have settled: up to the start of a turn still in
        progress, else up to the latest audio window."""
        a_cov = self.a_turn_start if self.a_in_turn else self.a_window_end
        b_cov = self.b_window_end
        for turn in self.b_turns.values():
            if turn.started and not turn.ended and turn.window_start is not None:
                b_cov = min(b_cov, turn.window_start)
        return min(a_cov, b_cov)

    def _b_words(self) -> list[Word]:
        return [Word(t, s, e) for _i, turn in sorted(self.b_turns.items()) if turn.ended for t, s, e in turn.words]

    def _update_agreement(self, end: float | None = None) -> None:
        if self.tracker is None:
            return
        if end is None:
            end = self._coverage() - WORD_TOLERANCE
        self.tracker.update(self.recent, self._b_words(), end)

    def _agreed(self) -> bool:
        return self.tracker is not None and self.tracker.seconds >= self.host.agreement

    def _consider(self) -> None:
        if self.new is None or self.pending is not None or self.a_in_turn:
            return
        if self.mode is Mode.FORCED or self._agreed():
            self.pending = max(self.a_last_end, self.new.offset)
            self.pending_since = self.host.now()

    def _evaluate(self) -> None:
        while self.new is not None and self.old is not None:
            if self.pending is None:
                while self.held and self.pending is None:
                    msg = self.held.pop(0)
                    self._emit_primary(self.old, msg)
                    if msg.get("type") == "TurnInfo" and msg.get("event") == "EndOfTurn":
                        self._consider()
                if self.pending is None:
                    if self.mode is Mode.FORCED:
                        if not self.a_in_turn:
                            self._consider()
                            if self.pending is not None:
                                continue
                        elif self.forced_since is not None and self.host.now() - self.forced_since > HARD_CUT_AFTER:
                            self._cut(self.a_last_end, "forced inside a turn", continue_turn=True)
                    return
            verdict = self._check(self.pending)
            if verdict == _CONFIRM:
                self._cut(self.pending, f"end of turn ({self.mode.value})")
                return
            if verdict == _WAIT:
                if self.host.now() - self.pending_since <= PENDING_TIMEOUT:
                    return
                logger.info("stream handoff: anchor %.3fs timed out waiting for stream %d", self.pending,
                            self.new.index)
            self.pending = None

    def _check(self, anchor: float) -> str:
        assert self.new is not None
        if self.mode is Mode.STRICT and not self._agreed():
            return _REJECT
        heard_a = self.a_last_end >= self.new.offset + EDGE_SECONDS
        caught_up = not heard_a
        in_turn: _Turn | None = None
        for _idx, turn in sorted(self.b_turns.items()):
            if turn.started and not turn.ended:
                in_turn = turn
            if not turn.words or not heard_a:
                continue
            for text, _start, end in turn.words:
                if abs(end - self.a_last_end) <= MATCH_TOLERANCE and (
                    self.mode is not Mode.STRICT or text == self.a_last_text
                ):
                    if turn.ended:
                        caught_up = True
                    elif turn is in_turn:
                        return _WAIT  # B is about to end the same turn
            if self.mode is not Mode.STRICT and turn.ended and turn.last_end is not None:
                if turn.last_end >= self.a_last_end - MATCH_TOLERANCE:
                    caught_up = True
        if not caught_up:
            return _WAIT
        if in_turn is not None:
            if in_turn.first_start is None:
                return _WAIT
            if in_turn.first_start < anchor - 0.05:
                return _REJECT
        return _CONFIRM

    def _cut(self, anchor: float, reason: str, continue_turn: bool = False) -> None:
        new = self.new
        assert new is not None
        turn_map: dict[int, int] = new.state.setdefault("turns", {})
        dropped: set[int] = new.state.setdefault("dropped", set())
        emit: list[dict[str, Any]] = []
        dropped_new = 0
        open_turn = None
        if continue_turn and self.a_in_turn and self.a_turn is not None:
            # A is inside a turn: B's latest open turn continues it, whenever it began.
            open_turns = [i for i, t in self.b_turns.items() if t.started and not t.ended]
            open_turn = max(open_turns) if open_turns else None
        if continue_turn and self.a_in_turn and self.a_turn is not None and open_turn is None:
            # B has not started a turn yet: its next turn continues A's open turn.
            last = max(self.b_turns, default=None)
            nxt = 0 if last is None else (last + 1 if self.b_turns[last].ended else last)
            turn_map[nxt] = self.a_turn
            new.state.setdefault("continued", set()).add(nxt)
        for idx, turn in sorted(self.b_turns.items()):
            if idx == open_turn and self.a_turn is not None:
                turn_map[idx] = self.a_turn
                for msg in turn.msgs:
                    if msg.get("event") == "StartOfTurn":
                        msg["event"] = "Update"  # the application already saw this turn start
                emit.extend(turn.msgs)
                continue
            before = turn.ended or (turn.first_start is not None and turn.first_start < anchor - 0.05)
            if before:
                dropped.add(idx)
                dropped_new += len(turn.words)
                continue
            if turn.started:
                emit.extend(turn.msgs)
        dropped_old = sum(len(_words(m)) for m in self.held if m.get("event") == "EndOfTurn")
        agreement = self.tracker.seconds if self.tracker is not None else 0.0
        agreed = self.mode is Mode.STRICT and reason.startswith("end of turn")
        old_final, new_final = self.a_window_end, self.b_window_end
        self._reset_handoff()
        self.handoffs += 1
        self.renumber = True
        info = CutoverInfo(anchor=r6(anchor), reason=reason, agreed=agreed, agreement=round(agreement, 1),
                           dropped_old=dropped_old, dropped_new=dropped_new, old_final=old_final,
                           new_final=new_final)
        for msg in emit:
            self._finish_emit(new, msg, None)
        self.host.cutover(info)


def _words(msg: dict[str, Any]) -> list[tuple[str, float, float]]:
    out = []
    for w in msg.get("words") or []:
        if isinstance(w, dict) and isinstance(w.get("start"), (int, float)) and isinstance(w.get("end"), (int, float)):
            out.append((normalize(w.get("word")), float(w["start"]), float(w["end"])))
    return out


def _shift(msg: dict[str, Any], offset: float) -> None:
    if not offset or msg.get("type") != "TurnInfo":
        return
    for key in ("audio_window_start", "audio_window_end"):
        if isinstance(msg.get(key), (int, float)):
            msg[key] = r6(msg[key] + offset)
    for w in msg.get("words") or []:
        if isinstance(w, dict):
            for key in ("start", "end"):
                if isinstance(w.get(key), (int, float)):
                    w[key] = r6(w[key] + offset)
