# src/pipeline/window.py
"""
Rolling analysis window — closed bars only.

Two things live here because they're one concept:
    Window       — closed bars, bounded, reconciled
    Depth config — the one place depth is configured, per TF

Policy (locked in):
    Lower TFs (1m/5m/15m)  → 15 days of bars (1m capped — see note)
    Higher TFs (1h/4h/D)   → 90 days of bars

Contract:
    • Closed bars are immutable and authoritative.
    • Every read can be gated with `as_of` for no-lookahead semantics.
    • reconcile_with() is idempotent; authoritative always wins.
    • A bar is appended only if its close_time is strictly > the last bar's.
    • Bars only. No ticks. No forming bars. The market has confirmed close.

Index contract
--------------
Index is a monotone sequence number per (symbol, tf) assigned at first
observation. Window.push does not invent an index — it records the one
supplied by the feed and asserts continuity (previous_index + 1).

Backfill assigns 0..N-1 (Fetcher._fetch_df). LiveFeed is seeded from the
last index in _closed at bootstrap time and assigns the next for each
new closed bar. Window.push never sees index < 0.

1m note:
    15 days of 1m = 21,600 bars. fvg._detect_raw is O(n²), so 21,600
    bars would hang the pipeline. Capped at 2,000 (~1.4 days).
"""
from __future__ import annotations

import bisect
import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable

from src.data_structures.structures import Candle


log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# PER-TF DEPTH CONFIG
# ═══════════════════════════════════════════════════════════════════
DEPTH_BY_TF: dict[str, int] = {
    "1m":  2_000,
    "5m":  4_320,
    "15m": 1_440,
    "1h":  2_160,
    "4h":    540,
    "D":      90,
}

DEFAULT_DEPTH = 500


def depth_for(tf: str) -> int:
    return DEPTH_BY_TF.get(tf, DEFAULT_DEPTH)


def validate(min_bars_by_tf: dict[str, int],
             slow_period_by_tf: dict[str, int]) -> None:
    """Fail loud at startup if a depth is too small to run a TF."""
    for tf, depth in DEPTH_BY_TF.items():
        need = min_bars_by_tf.get(tf, 0)
        if depth < need:
            raise RuntimeError(
                f"depth[{tf}]={depth} < MIN_BARS_BY_TF[{tf}]={need}"
            )
        slow = slow_period_by_tf.get(tf, 0)
        if slow and depth < slow + 4:
            raise RuntimeError(
                f"depth[{tf}]={depth} < slow MA period {slow} + lookback"
            )


# ═══════════════════════════════════════════════════════════════════
# RECONCILE REPORT
# ═══════════════════════════════════════════════════════════════════

@dataclass
class ReconcileReport:
    symbol: str
    tf:     str
    corrected:                list[tuple[datetime, Candle, Candle]] = field(default_factory=list)
    appended:                 list[datetime] = field(default_factory=list)
    missing_in_authoritative: list[datetime] = field(default_factory=list)
    final_count:              int = 0

    @property
    def changed(self) -> bool:
        return bool(self.corrected or self.appended)

    def summary(self) -> str:
        return (f"ReconcileReport({self.symbol} {self.tf} "
                f"corrected={len(self.corrected)} "
                f"appended={len(self.appended)} "
                f"missing={len(self.missing_in_authoritative)} "
                f"final={self.final_count})")


# ═══════════════════════════════════════════════════════════════════
# WINDOW
# ═══════════════════════════════════════════════════════════════════

class Window:
    """
    Closed bars for a single (symbol, tf), bounded by depth.

    Reads support an optional `as_of` argument: only bars whose
    close_time ≤ as_of are returned. This is the no-lookahead contract.

    Invariant: _closed is strictly sorted by utc_time (push enforces it).
    This is what makes `bars(as_of=)` O(log n) via bisect.
    """

    def __init__(self, depth: int, *, tf: str, symbol: str = ""):
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        self._depth = depth
        self.tf     = tf
        self.symbol = symbol
        self._closed: deque[Candle] = deque(maxlen=depth)
        self._last_reconcile_unix: int = 0
        self._next_index_seed: int = 0   # populated by _load_snapshot

    # ── config ───────────────────────────────────────────────────
    @property
    def depth(self) -> int:
        return self._depth

    def set_depth(self, depth: int) -> None:
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        if depth == self._depth:
            return
        self._depth = depth
        self._closed = deque(self._closed, maxlen=depth)

    # ── ingestion ────────────────────────────────────────────────
    def push(self, candle: Candle) -> None:
        """
        Append a newly-closed bar. Oldest evicts automatically.

        Index ownership: LiveFeed assigns the monotone index before
        dispatch. This method records it and asserts continuity. It does
        NOT invent an index. A negative index or an index gap is a
        wiring bug — logged at ERROR so it surfaces immediately.
        """
        if candle.symbol != self.symbol or candle.timeframe != self.tf:
            raise ValueError(
                f"push mismatch: got {candle.symbol}/{candle.timeframe} "
                f"into {self.symbol}/{self.tf}"
            )
        if self._closed and candle.utc_time <= self._closed[-1].utc_time:
            log.warning(
                "push DROPPED bar %s %s utc=%s (last=%s) — "
                "duplicate or out-of-order closed bar",
                self.symbol, self.tf,
                candle.utc_time, self._closed[-1].utc_time,
            )
            return

        if candle.index < 0:
            log.error(
                "push: negative index for %s %s (utc=%s) — feed did not "
                "assign an index. Dropping.",
                self.symbol, self.tf, candle.utc_time,
            )
            return

        if self._closed and candle.index != self._closed[-1].index + 1:
            log.error(
                "push: index gap  %s %s  prev=%d  got=%d  "
                "(feed re-seeded mid-run? reconcile happened?)",
                self.symbol, self.tf, self._closed[-1].index, candle.index,
            )

        self._closed.append(candle)

    def seed(self, bars: Iterable[Candle]) -> None:
        """Replace closed history, keeping the last `depth` bars."""
        self._closed = deque(bars, maxlen=self._depth)

    # ── reads (with no-lookahead as_of) ──────────────────────────
    def bars(self, *, as_of: datetime | None = None) -> tuple[Candle, ...]:
        """
        Immutable view. With as_of, only bars closed at or before as_of.

        _closed is sorted by utc_time, so this is O(log n) + slice copy.
        """
        if as_of is None:
            return tuple(self._closed)
        as_list = list(self._closed)            # sorted — see invariant
        i = bisect.bisect_right(as_list, as_of, key=lambda c: c.utc_time)
        return tuple(as_list[:i])

    def closed(self, *, as_of: datetime | None = None) -> list[Candle]:
        return list(self.bars(as_of=as_of))

    @property
    def last(self) -> Candle | None:
        return self._closed[-1] if self._closed else None

    @property
    def first(self) -> Candle | None:
        return self._closed[0] if self._closed else None

    def is_full(self) -> bool:
        return len(self._closed) == self._depth

    def is_fresh(self, now_unix: int, max_drift_s: int = 900) -> bool:
        """Reconcile freshness gate for the analysis layer."""
        if self._last_reconcile_unix == 0:
            return True
        return (now_unix - self._last_reconcile_unix) < max_drift_s

    def __len__(self) -> int:
        return len(self._closed)

    def __iter__(self):
        return iter(self._closed)

    def __getitem__(self, i):
        return self._closed[i]

    # ── reconciliation ───────────────────────────────────────────
    def reconcile_with(self, authoritative: list[Candle]) -> ReconcileReport:
        """
        Compare closed bars against authoritative history. Authoritative wins.

        Note: authoritative candles carry their own 0..N-1 indices from the
        fetch. After reconcile, _closed may be reindexed relative to the
        current _closed tail so the sequence stays monotone across the
        backfill→live boundary.
        """
        report = ReconcileReport(symbol=self.symbol, tf=self.tf)
        by_close = {c.utc_time: c for c in authoritative}

        corrected: list[Candle] = []
        for existing in self._closed:
            want = by_close.get(existing.utc_time)
            if want is None:
                report.missing_in_authoritative.append(existing.utc_time)
                corrected.append(existing)
                continue
            if (existing.open, existing.high, existing.low, existing.close) \
                    != (want.open, want.high, want.low, want.close):
                report.corrected.append((existing.utc_time, existing, want))
                corrected.append(want)
            else:
                corrected.append(existing)

        last_close = corrected[-1].utc_time if corrected else None
        for c in authoritative:
            if last_close is None or c.utc_time > last_close:
                corrected.append(c)
                report.appended.append(c.utc_time)

        self._closed = deque(corrected[-self._depth:], maxlen=self._depth)
        self._last_reconcile_unix = int(datetime.now().timestamp())
        report.final_count = len(self._closed)
        return report


__all__ = [
    "Window", "ReconcileReport",
    "DEPTH_BY_TF", "DEFAULT_DEPTH", "depth_for", "validate",
]