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

Turns can be long (tens of seconds without a pause), so agreement also
counts the words of turns still in progress, up to ``STABLE_SECONDS`` behind
both streams' latest audio window and never past the start of the last word
of a turn in progress (Flux can report a turn's words, and its StartOfTurn,
a few seconds after its audio window has passed them). Once the streams have agreed while A is
inside a turn, the cut is made inside it, at the end of an A word that B
has too: the session turn keeps A's words up to that point and takes B's
words after it. Every later message of that B turn is rewritten the same
way (A's words, then B's), so its ``Update`` and ``EndOfTurn`` carry the
whole session turn, and its ``StartOfTurn`` becomes an ``Update``.

If the streams have not agreed after ``handoff_max_overlap`` seconds, the
next turn boundary is accepted on time alone; if A is still inside one turn
10 seconds later, or A ends while B is open, the cut is made inside the turn
at A's last word, in the same way.
"""

from __future__ import annotations

from typing import Any

from ..transport import logger
from .strategy import CutoverInfo, HandoffHost, HandoffStrategy, Mode, Role, StreamInfo, dumps, parse, r6
from .words import AgreementTracker, Word, normalize

PENDING_TIMEOUT = 4.0  # seconds of wall clock A's messages may be held
MATCH_TOLERANCE = 0.4  # seconds between A's and B's last word of a turn
HARD_CUT_AFTER = 10.0  # seconds past the deadline before cutting inside a turn
EDGE_SECONDS = 0.3
HISTORY_SECONDS = 180.0
# Words count for agreement only this far behind the stream's latest audio
# window. Measured on Flux STT: a turn's words are first reported up to about
# 4 s after the audio window has passed them, and StartOfTurn up to about 4 s
# after the turn's first word.
STABLE_SECONDS = 5.0
# Seconds of agreement inside a turn before cutting there instead of waiting
# for the turn to end.
IN_TURN_WAIT = 4.0

_WAIT, _REJECT, _CONFIRM = "wait", "reject", "confirm"


class _Turn:
    __slots__ = ("msgs", "started", "ended", "words", "raw", "first_start", "last_end", "last_text",
                 "window_start")

    def __init__(self) -> None:
        self.window_start: float | None = None
        self.msgs: list[dict[str, Any]] = []
        self.started = False
        self.ended = False
        self.words: list[tuple[str, float, float]] = []
        self.raw: list[dict[str, Any]] = []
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
        self.a_open: list[dict[str, Any]] = []  # words of A's open turn, as last emitted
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
        self.agreed_in_turn_since: float | None = None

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

    def resume_point(self) -> float | None:
        return self.a_turn_start if self.a_in_turn else self.a_last_end

    def emergency(self) -> None:
        if self.new is None or self.old is None:
            return
        old = self.old
        held, self.held = self.held, []
        self.pending = None
        for msg in held:
            self._emit_primary(old, msg)
        if self.a_in_turn:
            self._cut_inside(None, "primary stream ended", force=True)
        else:
            self._cut(self.a_last_end, "primary stream ended")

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
            if self.new is not None and self.pending is not None and msg.get("type") == "TurnInfo":
                # Only turn messages can be replaced by the new stream's; the
                # application still gets the old stream's acks and errors.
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
                    turn.raw = [w for w in msg.get("words") or [] if isinstance(w, dict)]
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
                pending = stream.state.get("pending_continue")
                if pending is not None and idx not in turn_map:
                    target, continue_at = pending
                    turn_start = continue_at[2]
                    if not any((s + e) / 2 > turn_start for _t, s, e in _words(msg)):
                        if msg.get("event") == "EndOfTurn":
                            dropped.add(idx)  # a turn the application already has from A
                        return
                    del stream.state["pending_continue"]
                    turn_map[idx] = target
                    stream.state.setdefault("merge", {})[idx] = continue_at
                floor = stream.state.get("floor")
                if (floor is not None and idx not in stream.state.get("merge", {})
                        and not _after_floor(msg, floor, idx in turn_map, stream.state.setdefault("waiting", set()),
                                             dropped)):
                    return
                if idx not in turn_map:
                    base = self.a_turn if self.a_turn is not None else -1
                    used = max(turn_map.values(), default=base)
                    turn_map[idx] = max(base, used) + 1
                msg["turn_index"] = turn_map[idx]
                merge = stream.state.get("merge", {}).get(idx)
                if merge is not None:
                    _merge(msg, *merge)
                    if msg.get("event") == "StartOfTurn":
                        msg["event"] = "Update"  # continues a turn the application already saw start
            end = msg.get("audio_window_end")
            if isinstance(end, (int, float)) and end < self.a_window_end:
                msg["audio_window_end"] = self.a_window_end  # B lags A by a few frames at the cut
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
                self.a_open = []
            elif event == "StartOfTurn" or _words(msg):
                self.a_open = [w for w in msg.get("words") or [] if isinstance(w, dict)]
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
        """Audio both streams have settled: their latest audio windows, less
        a margin, and not past the start of the last word of a turn in
        progress. Flux can report a turn's latest words a few seconds after
        its audio window has passed them, and the last word can still change."""
        a = _settled(self.a_window_end, _words({"words": self.a_open}) if self.a_in_turn else None,
                     self.a_turn_start)
        b_open = None
        for _idx, turn in sorted(self.b_turns.items()):
            if turn.started and not turn.ended:
                b_open = turn
        b = _settled(self.b_window_end, b_open.words if b_open is not None else None,
                     b_open.window_start if b_open is not None else None)
        return min(a, b)

    def _a_words(self) -> list[Word]:
        return self.recent + [Word(t, st, en) for t, st, en in _words({"words": self.a_open})]

    def _b_words(self) -> list[Word]:
        return [Word(t, s, e) for _i, turn in sorted(self.b_turns.items()) for t, s, e in turn.words]

    def _update_agreement(self, end: float | None = None) -> None:
        if self.tracker is None:
            return
        if end is None:
            end = self._coverage()
        self.tracker.update(self._a_words(), self._b_words(), end)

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
                    if self._inside_due() and self._cut_inside(None, f"inside a turn ({self.mode.value})"):
                        return
                    if self.mode is Mode.FORCED:
                        if not self.a_in_turn:
                            self._consider()
                            if self.pending is not None:
                                continue
                        elif self.forced_since is not None and self.host.now() - self.forced_since > HARD_CUT_AFTER:
                            self._cut_inside(None, "forced inside a turn", force=True)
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

    def _inside_due(self) -> bool:
        """True once the streams have agreed for ``IN_TURN_WAIT`` seconds
        while A stays inside a turn: a turn boundary, if one comes soon, is
        the cleaner cut."""
        if not (self.a_in_turn and self._agreed()):
            self.agreed_in_turn_since = None
            return False
        now = self.host.now()
        if self.agreed_in_turn_since is None:
            self.agreed_in_turn_since = now
        return now - self.agreed_in_turn_since >= IN_TURN_WAIT

    def _cut_inside(self, _unused: None, reason: str, force: bool = False) -> bool:
        """Cuts inside A's open turn at the end of an A word: the latest one
        B has too (same text, end within ``MATCH_TOLERANCE``) and that both
        streams have settled; with ``force``, A's last word whatever B has.
        Returns False when there is no such word yet."""
        if self.new is None or self.a_turn is None:
            return False
        a_words = _words({"words": self.a_open})
        if not a_words:
            if not force:
                return False
            point = self.a_turn_start
        else:
            point = None
            settled = self._coverage()
            if not force:
                b_ends = [(t, e) for turn in self.b_turns.values() for t, _s, e in turn.words]
                for text, _start, end in reversed(a_words):
                    if end > settled or end < self.new.offset + EDGE_SECONDS:
                        continue
                    if any(t == text and abs(e - end) <= MATCH_TOLERANCE for t, e in b_ends):
                        point = end
                        break
                if point is None:
                    return False
            else:
                point = a_words[-1][2]
        assert point is not None
        prefix = [dict(w) for w in self.a_open if isinstance(w.get("end"), (int, float)) and w["end"] <= point + 1e-6]
        self._cut(point, reason, continue_at=(prefix, point, self.a_turn_start))
        return True

    def _cut(self, anchor: float, reason: str, continue_at: tuple[list[dict[str, Any]], float, float] | None = None
             ) -> None:
        new = self.new
        assert new is not None
        turn_map: dict[int, int] = new.state.setdefault("turns", {})
        dropped: set[int] = new.state.setdefault("dropped", set())
        emit: list[dict[str, Any]] = []
        dropped_new = 0
        cont: int | None = None
        if continue_at is not None and self.a_turn is not None and not self.b_turns:
            # B has sent no turn yet (a replacement stream opened after a
            # failure, from before A's open turn): its first turn with a word
            # inside A's open turn continues it, and earlier ones are dropped.
            new.state["pending_continue"] = (self.a_turn, continue_at)
        elif continue_at is not None and self.a_turn is not None:
            # The first B turn with a word after the cut point, or still open,
            # continues A's open turn; if there is none yet, B's next turn does.
            point = continue_at[1]
            for idx, turn in sorted(self.b_turns.items()):
                if (turn.started and not turn.ended) or any((s + e) / 2 > point for _t, s, e in turn.words):
                    cont = idx
                    break
            if cont is None:
                last = max(self.b_turns, default=None)
                cont = 0 if last is None else (last + 1 if self.b_turns[last].ended else last)
            turn_map[cont] = self.a_turn
            new.state.setdefault("merge", {})[cont] = continue_at
        for idx, turn in sorted(self.b_turns.items()):
            if cont is not None:
                if idx < cont:
                    dropped.add(idx)
                    dropped_new += len(turn.words)
                elif idx == cont:
                    if turn.msgs:
                        emit.append(turn.msgs[-1])  # its latest state; earlier ones are superseded
                else:
                    emit.extend(turn.msgs)
                continue
            # A turn B has finished is before the cut only if it ended by the
            # anchor: B can be ahead of A and have finished later turns too.
            ended_before = turn.ended and (turn.last_end is None or turn.last_end <= anchor + MATCH_TOLERANCE)
            before = ended_before or (turn.first_start is not None and turn.first_start < anchor - 0.05)
            if before:
                dropped.add(idx)
                dropped_new += len(turn.words)
                continue
            if turn.started:
                emit.extend(turn.msgs)
        dropped_old = sum(len(_words(m)) for m in self.held if m.get("event") == "EndOfTurn")
        agreement = self.tracker.seconds if self.tracker is not None else 0.0
        agreed = self.mode is Mode.STRICT and not reason.startswith(("forced", "primary"))
        old_final, new_final = self.a_window_end, self.b_window_end
        # Turns the new stream starts after the cut obey the same cut: a
        # replacement stream opened after a failure has none yet at the cut.
        new.state["floor"] = continue_at[1] if continue_at is not None else anchor
        self._reset_handoff()
        self.handoffs += 1
        self.renumber = True
        info = CutoverInfo(anchor=r6(anchor), reason=reason, agreed=agreed, agreement=round(agreement, 1),
                           dropped_old=dropped_old, dropped_new=dropped_new, old_final=old_final,
                           new_final=new_final)
        for msg in emit:
            self._finish_emit(new, msg, None)
        self.host.cutover(info)


def _after_floor(msg: dict[str, Any], floor: float, shown: bool, waiting: set[int], dropped: set[int]) -> bool:
    """For a new-stream turn that is not a continued one: keeps only its
    words after ``floor`` (a no-op for turns that begin after it). A turn not
    ``shown`` yet with no such words is held back (``waiting``), and dropped
    if it ends that way; its first message shown becomes its
    ``StartOfTurn``. False when the message is not to be shown."""
    idx = msg["turn_index"]
    words = [w for w in msg.get("words") or [] if isinstance(w, dict)]
    kept = [w for w in words if isinstance(w.get("start"), (int, float)) and isinstance(w.get("end"), (int, float))
            and (w["start"] + w["end"]) / 2 > floor + 0.02]
    if not kept and not shown:
        window = msg.get("audio_window_start")
        if not words and isinstance(window, (int, float)) and window >= floor:
            return True  # a turn that begins after the cut, with no words yet
        if msg.get("event") == "EndOfTurn":
            dropped.add(idx)
        else:
            waiting.add(idx)
        return False
    if kept and len(kept) != len(words):
        msg["words"] = kept
        msg["transcript"] = " ".join(str(w.get("word", "")) for w in kept)
        if isinstance(msg.get("audio_window_start"), (int, float)):
            msg["audio_window_start"] = max(msg["audio_window_start"], kept[0]["start"])
    if idx in waiting:
        waiting.discard(idx)
        if msg.get("event") != "EndOfTurn":
            msg["event"] = "StartOfTurn"
    return True


def _settled(window_end: float, open_words: list[tuple[str, float, float]] | None,
             open_start: float | None) -> float:
    """How far one stream's words are settled. ``open_words`` is None when
    the stream is not in a turn."""
    settled = window_end - STABLE_SECONDS
    if open_words is not None:
        if open_words:
            settled = min(settled, open_words[-1][1])
        elif open_start is not None:
            settled = min(settled, open_start)
    return settled


def _merge(msg: dict[str, Any], prefix: list[dict[str, Any]], point: float, window_start: float) -> None:
    """Rewrites a message of the B turn that continues A's open turn: A's
    words up to ``point``, then B's words after it."""
    if msg.get("type") != "TurnInfo":
        return
    timed = [w for w in msg.get("words") or [] if isinstance(w, dict) and isinstance(w.get("start"), (int, float))
             and isinstance(w.get("end"), (int, float))]
    own = [w for w in timed if (w["start"] + w["end"]) / 2 > point]
    if own and prefix and _same_word(own[0], prefix[-1]):
        # The new stream may place A's last words a little later. A ends with
        # a run of the same word ("no no"): the copies the new stream has up
        # to the cut are its own; any of the run it is missing there, it
        # placed after the cut, and those are not further words.
        text = normalize(prefix[-1].get("word"))
        a_run = _trailing_run([w for w in prefix if isinstance(w, dict)], text)
        b_run = _trailing_run([w for w in timed if (w["start"] + w["end"]) / 2 <= point], text)
        drop = 0
        while drop < min(a_run - b_run, len(own)) and _same_word(own[drop], prefix[-1]):
            drop += 1
        own = own[drop:]
    if prefix and isinstance(prefix[-1].get("end"), (int, float)):
        floor = prefix[-1]["end"]
        own = [dict(w, start=min(floor, w["end"])) if w["start"] < floor else w for w in own]  # keep times in order
    words = [dict(w) for w in prefix] + own
    msg["words"] = words
    msg["transcript"] = " ".join(str(w.get("word", "")) for w in words)
    if isinstance(msg.get("audio_window_start"), (int, float)):
        msg["audio_window_start"] = window_start  # where the session turn began


def _trailing_run(words: list[dict[str, Any]], text: str) -> int:
    """How many words at the end of ``words`` have this text."""
    n = 0
    for w in reversed(words):
        if normalize(w.get("word")) != text:
            break
        n += 1
    return n


def _same_word(w: dict[str, Any], ref: dict[str, Any]) -> bool:
    """Same text, starting within a second of ``ref``."""
    return normalize(w.get("word")) == normalize(ref.get("word")) and abs(w["start"] - ref["start"]) <= 1.0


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
