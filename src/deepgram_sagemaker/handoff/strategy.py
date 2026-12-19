"""Per-API handoff strategies.

The handoff transport (:mod:`.transport`) owns the streams: it opens the next
stream, replays audio into it, routes control messages, and closes the old
stream. A strategy owns the *messages*: it sees every message from every
stream, decides what the application receives, and tells the transport when
the new stream may take over (:meth:`HandoffHost.cutover`).

Strategies are chosen from the request path. To support another API (for
example text-to-speech), subclass :class:`HandoffStrategy` and call
:func:`register_strategy` with its path.
"""

from __future__ import annotations

import enum
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


class Mode(enum.Enum):
    """STRICT: cut over only after the streams agree for ``handoff_agreement``
    seconds, at a clean anchor. FORCED: the overlap has lasted
    ``handoff_max_overlap`` seconds (or the old stream reached
    ``max_stream_duration``); cut at the best boundary available."""

    STRICT = "strict"
    FORCED = "forced"


class Role(enum.Enum):
    PRIMARY = "primary"  # its messages reach the application
    CANDIDATE = "candidate"  # the next stream, during the overlap
    DRAINING = "draining"  # the old stream, after cutover


@dataclass
class StreamInfo:
    """What a strategy knows about one stream."""

    index: int  # 0 for the first stream of the session, then 1, 2, ...
    offset: float  # global audio time, in seconds, of the stream's first byte
    role: Role
    suppress_acks: int = 0  # Configure replies to hide (from replayed Configure messages)
    live_from: float = 0.0  # global audio time from which the stream gets live audio (after its pre-roll)
    state: dict[str, Any] = field(default_factory=dict)  # strategy-owned scratch space


@dataclass
class CutoverInfo:
    """Facts about one cutover, for the log."""

    anchor: float
    reason: str
    agreed: bool = False  # True: cut after agreement; False: forced
    agreement: float = 0.0  # seconds of unbroken agreement reached
    matched_words: int = 0
    compared_words: int = 0
    speaker_map: dict[int, int] | None = None
    dropped_old: int = 0
    dropped_new: int = 0
    old_final: float = 0.0  # audio time the old stream's final results reached
    new_final: float = 0.0  # audio time the new stream's final results reached


class HandoffHost(Protocol):
    def emit(self, message: str) -> None: ...
    def cutover(self, info: CutoverInfo) -> None: ...
    def now(self) -> float: ...
    def send_control(self, stream: StreamInfo, message: str) -> None: ...
    @property
    def agreement(self) -> float: ...


class HandoffStrategy:
    """Base class. The default behaviour passes the primary stream through
    and never cuts over, which is safe for any API."""

    def __init__(self, host: HandoffHost, params: dict[str, str]) -> None:
        self.host = host
        self.params = params
        self.handoffs = 0

    # Session-level checks -------------------------------------------------

    def unsupported_reason(self) -> str | None:
        """Return a reason when this session's options rule out a handoff."""
        return None

    # Stream lifecycle ------------------------------------------------------

    def begin(self, old: StreamInfo, new: StreamInfo) -> None:
        """The new stream is open and has its pre-roll audio queued."""

    def abort(self, new: StreamInfo) -> None:
        """The handoff to ``new`` is cancelled; the old stream stays primary."""

    def evaluate(self, mode: Mode) -> None:
        """Called periodically while a handoff is in progress."""

    def resume_point(self) -> float | None:
        """Session time a replacement stream should start transcribing from
        when the primary fails with no candidate open (the end of what the
        application has as final); None when unknown."""
        return None

    def emergency(self) -> None:
        """The primary stream ended while a candidate was open: cut over now."""
        self.host.cutover(CutoverInfo(anchor=0.0, reason="primary stream ended"))

    # Messages ------------------------------------------------------------

    def on_message(self, stream: StreamInfo, text: str) -> None:
        if stream.role is Role.PRIMARY:
            self.host.emit(text)

    def is_ack(self, msg: dict[str, Any]) -> bool:
        return msg.get("type") in ("ConfigureSuccess", "ConfigureFailure")

    def take_ack(self, stream: StreamInfo, msg: dict[str, Any]) -> bool:
        """True when ``msg`` answers a replayed Configure and must be hidden."""
        if stream.suppress_acks > 0 and self.is_ack(msg):
            stream.suppress_acks -= 1
            return True
        return False


StrategyFactory = Callable[[HandoffHost, dict[str, str]], HandoffStrategy]

_REGISTRY: dict[str, StrategyFactory] = {}


def register_strategy(invocation_path: str, factory: StrategyFactory) -> None:
    """Register the strategy used for ``invocation_path`` (e.g. ``"v1/listen"``)."""
    _REGISTRY[invocation_path.strip("/")] = factory


def strategy_for(invocation_path: str) -> StrategyFactory | None:
    return _REGISTRY.get(invocation_path.strip("/"))


def parse(text: str) -> dict[str, Any] | None:
    try:
        msg = json.loads(text)
    except (ValueError, TypeError):
        return None
    return msg if isinstance(msg, dict) else None


def dumps(msg: dict[str, Any]) -> str:
    return json.dumps(msg)


def r6(x: float) -> float:
    return round(x, 6)
