"""Word alignment and speaker remapping across two streams.

Both streams transcribe the same audio during the overlap, so their words
can be paired by text and time. The pairs decide where the new stream's
transcript continues the old one, and they vote on which speaker label of
the new stream belongs to which label the application has already seen.
"""

from __future__ import annotations

import string
from collections import Counter
from dataclasses import dataclass

_PUNCT = str.maketrans({c: None for c in string.punctuation})

# Two words can pair only if their midpoints are this close (seconds).
MATCH_TOLERANCE = 0.6


@dataclass
class Word:
    """A word on the global audio timeline."""

    text: str  # normalized: lowercase, no punctuation
    start: float
    end: float
    speaker: int | None = None

    @property
    def mid(self) -> float:
        return (self.start + self.end) / 2


def normalize(text: str | None) -> str:
    return (text or "").lower().translate(_PUNCT).strip()


def align(a: list[Word], b: list[Word], tolerance: float = MATCH_TOLERANCE) -> list[tuple[int, int]]:
    """Longest common subsequence of ``a`` and ``b`` where a pair must have the
    same text and midpoints within ``tolerance``. Returns index pairs in order.
    Ties prefer the pairing with the smaller time difference."""
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return []
    # score[i][j] = (matches, -total_time_error) for a[i:], b[j:]
    score = [[(0, 0.0)] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        row, nxt = score[i], score[i + 1]
        for j in range(m - 1, -1, -1):
            best = max(nxt[j], row[j + 1])
            if a[i].text and a[i].text == b[j].text:
                err = abs(a[i].mid - b[j].mid)
                if err <= tolerance:
                    cand = (nxt[j + 1][0] + 1, nxt[j + 1][1] - err)
                    best = max(best, cand)
            row[j] = best
    pairs: list[tuple[int, int]] = []
    i = j = 0
    while i < n and j < m:
        cur = score[i][j]
        if a[i].text and a[i].text == b[j].text:
            err = abs(a[i].mid - b[j].mid)
            if err <= tolerance and cur == (score[i + 1][j + 1][0] + 1, score[i + 1][j + 1][1] - err):
                pairs.append((i, j))
                i += 1
                j += 1
                continue
        if score[i + 1][j] == cur:
            i += 1
        else:
            j += 1
    return pairs


def vote_speakers(a: list[Word], b: list[Word], pairs: list[tuple[int, int]]) -> dict[int, int]:
    """Map the new stream's local speaker ids (``b``) to the global ids carried
    by ``a``.

    Each aligned word pair is one vote. Pairs are assigned one-to-one in order
    of votes; then a remaining new-stream speaker is also mapped onto an
    already-used global id when at least 3 votes and 80 % of its votes agree
    (the new stream split one known speaker into two labels). Speakers left
    out get fresh ids from the caller.
    """
    votes: Counter[tuple[int, int]] = Counter()
    totals: Counter[int] = Counter()
    for i, j in pairs:
        sa, sb = a[i].speaker, b[j].speaker
        if sa is None or sb is None:
            continue
        votes[(sb, sa)] += 1
        totals[sb] += 1
    mapping: dict[int, int] = {}
    used: set[int] = set()
    for (sb, sa), _count in sorted(votes.items(), key=lambda kv: (-kv[1], kv[0])):
        if sb in mapping or sa in used:
            continue
        mapping[sb] = sa
        used.add(sa)
    for sb, total in totals.items():
        if sb in mapping:
            continue
        best_sa, best = max(((sa, c) for (s, sa), c in votes.items() if s == sb), key=lambda x: x[1])
        if best >= 3 and best >= 0.8 * total:
            mapping[sb] = best_sa
    return mapping


class SpeakerMap:
    """Local-to-global speaker ids for one stream. Unknown local ids get the
    next fresh global id from the shared :class:`SpeakerRegistry`."""

    def __init__(self, registry: SpeakerRegistry, initial: dict[int, int] | None = None, identity: bool = False):
        self._registry = registry
        self._map: dict[int, int] = dict(initial or {})
        self._identity = identity
        for g in self._map.values():
            registry.note(g)

    def __call__(self, local: int) -> int:
        g = self._map.get(local)
        if g is None:
            g = local if self._identity and not self._registry.taken(local) else self._registry.fresh()
            self._map[local] = g
            self._registry.note(g)
        return g

    @property
    def mapping(self) -> dict[int, int]:
        return dict(self._map)


class SpeakerRegistry:
    """Global speaker ids handed out so far in the session."""

    def __init__(self) -> None:
        self._seen: set[int] = set()

    def note(self, g: int) -> None:
        self._seen.add(g)

    def taken(self, g: int) -> bool:
        return g in self._seen

    def fresh(self) -> int:
        g = max(self._seen) + 1 if self._seen else 0
        self._seen.add(g)
        return g
