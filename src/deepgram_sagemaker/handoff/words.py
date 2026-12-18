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
    """Local-to-global speaker ids for one stream.

    A local id not mapped at the cutover (that speaker was silent during the
    overlap) takes the known global id this stream has not used yet that was
    heard most recently: in a conversation, a speaker who reappears after a
    handoff is far more often a returning speaker than a new one. Only when
    every known id is already used by this stream does it get a fresh id. The
    first stream keeps its own ids."""

    def __init__(self, registry: SpeakerRegistry, initial: dict[int, int] | None = None, identity: bool = False):
        self._registry = registry
        self._map: dict[int, int] = dict(initial or {})
        self._identity = identity
        for g in self._map.values():
            registry.note(g)

    def __call__(self, local: int) -> int:
        g = self._map.get(local)
        if g is None:
            if self._identity and not self._registry.taken(local):
                g = local
            else:
                g = self._registry.unused(set(self._map.values()))
            self._map[local] = g
        self._registry.heard(g)
        return g

    @property
    def mapping(self) -> dict[int, int]:
        return dict(self._map)


class SpeakerRegistry:
    """Global speaker ids handed out so far in the session, and when each
    was last heard."""

    def __init__(self) -> None:
        self._seen: set[int] = set()
        self._heard: dict[int, int] = {}
        self._clock = 0

    def note(self, g: int) -> None:
        self._seen.add(g)

    def taken(self, g: int) -> bool:
        return g in self._seen

    def heard(self, g: int) -> None:
        self._seen.add(g)
        self._clock += 1
        self._heard[g] = self._clock

    def unused(self, used: set[int]) -> int:
        """The most recently heard known id not in ``used``, else a fresh one."""
        free = [g for g in self._seen if g not in used]
        if free:
            return max(free, key=lambda g: self._heard.get(g, 0))
        return self.fresh()

    def fresh(self) -> int:
        g = max(self._seen) + 1 if self._seen else 0
        self._seen.add(g)
        return g


# Agreement is measured on at most this much recent audio, to bound the cost.
AGREEMENT_WINDOW = 60.0


class AgreementTracker:
    """Measures how long the two streams have agreed without a break.

    Each update aligns the old stream's words (``a``, session speaker ids)
    with the new stream's words (``b``, its own speaker ids) up to ``end``,
    a point both streams have finalized. A disagreement is a word one stream
    has and the other does not, or, with ``speakers``, an aligned pair whose
    new-stream label does not map to the old stream's label under the
    majority mapping. The agreement starts after the latest disagreement.
    """

    def __init__(self, start: float, tolerance: float = MATCH_TOLERANCE) -> None:
        self.start = start
        self.agree_from = start
        self.end = start
        self.best = 0.0
        self.tolerance = tolerance
        self.mismatches = 0

    @property
    def seconds(self) -> float:
        return max(0.0, self.end - self.agree_from)

    def update(self, a: list[Word], b: list[Word], end: float, speakers: bool = False) -> float:
        if end <= self.end:
            return self.seconds
        tol = self.tolerance
        lo = max(self.agree_from, end - AGREEMENT_WINDOW)
        # Both sides take words up to ``tol`` past the edges for matching: a
        # word on the edge can fall inside on one stream and outside on the
        # other. Only words inside [lo, end] count as unmatched.
        aw = [w for w in a if lo - tol <= w.mid <= end + tol]
        bw = [w for w in b if lo - tol <= w.mid <= end + tol]
        pairs = align(aw, bw)
        bad = self.agree_from
        matched_a = {i for i, _ in pairs}
        matched_b = {j for _, j in pairs}
        for i, w in enumerate(aw):
            if i not in matched_a and lo <= w.mid <= end:
                bad = max(bad, w.end)
        for j, w in enumerate(bw):
            if j not in matched_b and lo <= w.mid <= end:
                bad = max(bad, w.end)
        if speakers:
            mapping = vote_speakers(aw, bw, pairs)
            for i, j in pairs:
                sa, sb = aw[i].speaker, bw[j].speaker
                if sa is not None and sb is not None and mapping.get(sb) != sa and lo <= aw[i].mid <= end:
                    bad = max(bad, aw[i].end)
        if bad > self.agree_from:
            self.mismatches += 1
        self.agree_from = min(max(self.agree_from, bad), end)
        self.end = end
        self.best = max(self.best, self.seconds)
        return self.seconds
