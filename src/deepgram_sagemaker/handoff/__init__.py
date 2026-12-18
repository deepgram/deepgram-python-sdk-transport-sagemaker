"""Seamless handoff of long sessions to fresh SageMaker streams.

See :mod:`.transport` for the stream lifecycle and :mod:`.strategy` for how
per-API strategies reconcile the results of two streams.
"""

from __future__ import annotations

from .audio import query_params
from .formats import static_reason
from .listen_v1 import ListenV1Strategy
from .listen_v2 import ListenV2Strategy
from .strategy import (
    CutoverInfo,
    HandoffHost,
    HandoffStrategy,
    Mode,
    Role,
    StreamInfo,
    register_strategy,
    strategy_for,
)
from .transport import HandoffTransport

register_strategy("v1/listen", ListenV1Strategy)
register_strategy("v2/listen", ListenV2Strategy)


def handoff_unsupported_reason(invocation_path: str, query_string: str) -> str | None:
    """Why a session with this path and query cannot use the handoff, or
    ``None`` when it can. Containers are detected later, on the first audio."""
    factory = strategy_for(invocation_path)
    if factory is None:
        return f"no handoff strategy for {invocation_path}"
    params = query_params(query_string)
    reason = static_reason(params)
    if reason is not None:
        return reason
    if factory is ListenV1Strategy and params.get("multichannel", "").lower() in ("true", "1", "yes"):
        return "multichannel=true is not supported"
    return None


__all__ = [
    "CutoverInfo",
    "HandoffHost",
    "HandoffStrategy",
    "HandoffTransport",
    "ListenV1Strategy",
    "ListenV2Strategy",
    "Mode",
    "Role",
    "StreamInfo",
    "handoff_unsupported_reason",
    "register_strategy",
]
