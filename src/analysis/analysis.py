# src/analysis/analysis.py
"""
Analysis — the entry point.

Responsibilities:
    1. Warm up: verify every (symbol, tf) window is "working" (live gate).
    2. Catch up: replay FULL history oldest → newest through Layer0.
    3. Drive layer_0 on every closed-bar arrival (live).
    4. Own the EventBus and Layer0 instances.

It does NOT contain analysis logic — that lives in layer_0 / fractals / legs.
It does NOT print — that's a listener (printer.EventPrinter).
It does NOT own the feed or windows — those come from bootstrap().

Catch-up vs live:
    • catch_up()   replays the FULL window. No MIN_BARS gate — engines see
                   every bar from bar 3 onward. This is the "analyse all the
                   bars" mode. O(n²) per TF — expect minutes on 6 months.
    • on_time()    live path. Gated by MIN_BARS_BY_TF per TF so live analysis
                   never runs on a freshly-filled window.
"""
from __future__ import annotations

import bisect
import logging
from collections import defaultdict
from datetime import datetime, timezone
from typing import Callable

from src.pipeline.access import DataLayer, wire_analysis_arrival
from src.analysis.events import Event, EventBus
from src.analysis.layer_0 import Layer0

log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# WARMUP POLICY (live gate only — NOT applied during catch_up)
# ═══════════════════════════════════════════════════════════════════

MIN_BARS_BY_TF: dict[str, int] = {
    "1m":  500,
    "5m":  500,
    "15m": 500,
    "1h":  500,
    "4h":  300,
    "D":    60,
}

WARMUP_DAYS_BY_TF: dict[str, int] = {
    "1m":  1,
    "5m":  15,
    "15m": 15,
    "1h":  40,
    "4h":  20,
    "D":   20,
}

DEFAULT_WARMUP_DAYS = 10


class WarmupError(RuntimeError):
    """Raised when a window cannot reach the minimum bar count."""


# ═══════════════════════════════════════════════════════════════════
# Analysis
# ═══════════════════════════════════════════════════════════════════

class Analysis:
    """Entry point. Owns the bus and layer_0. Printing is a listener."""

    def __init__(self, layer: DataLayer, *,
                 listeners: list[Callable[[EventBus], None]] | None = None):
        self.layer = layer
        self.bus = EventBus()
        self.layer_0 = Layer0(self.bus)
        for factory in (listeners or []):
            factory(self.bus)

    # ── warmup (live health check) ───────────────────────────
    def warm_up(self, *, strict: bool = True) -> None:
        problems: list[str] = []
        now = datetime.now(timezone.utc)

        for (sym, tf), w in self.layer.windows.items():
            n = len(w)
            need = MIN_BARS_BY_TF.get(tf, 0)
            if n < need:
                problems.append(f"{sym} {tf}: {n} bars < MIN_BARS_BY_TF={need}")
                continue
            first = w.first
            if first is not None:
                age_days = (now - first.utc_time).days
                min_days = WARMUP_DAYS_BY_TF.get(tf, DEFAULT_WARMUP_DAYS)
                if age_days < min_days:
                    problems.append(
                        f"{sym} {tf}: oldest bar is {age_days}d old "
                        f"< WARMUP_DAYS_BY_TF={min_days}"
                    )

        if not problems:
            log.info("warm_up OK  windows=%d", len(self.layer.windows))
            return
        msg = "warm_up FAILED:\n  " + "\n  ".join(problems)
        if strict:
            raise WarmupError(msg)
        log.warning(msg)

    # ── readiness (live gate) ────────────────────────────────
    def _ready_tfs(self, symbol: str) -> set[str]:
        ready: set[str] = set()
        for (sym, tf), w in self.layer.windows.items():
            if sym != symbol:
                continue
            if len(w) >= MIN_BARS_BY_TF.get(tf, 0):
                ready.add(tf)
        return ready

    # ── per-time entry point (live) ──────────────────────────
    def on_time(self, symbol: str, as_of: datetime, tfs: set[str]) -> None:
        ready = self._ready_tfs(symbol)
        tfs = {tf for tf in tfs if tf in ready}
        if not tfs:
            return
        snap = self.layer.snapshot(symbol, as_of=as_of, tfs=tfs)
        if not snap:
            return
        log.debug("on_time  sym=%s  as_of=%s  tfs=%s",
                  symbol, as_of.isoformat(), sorted(tfs))
        self.layer_0.step(symbol, as_of, snap)

    # ── catch-up: replay FULL history oldest → newest ────────
    def catch_up(self) -> int:
        """
        Replay each TF's FULL window through Layer0, oldest → newest,
        in sequential time order (not by timeframe).

        NO GATE — engines see every bar from bar 3 onward.
        Every swing, every leg, every classification across the entire
        window is emitted. This is the "analyse all the bars" mode.

        Cost: O(n²) per TF — analyze_full re-runs on the growing slice
        each cursor step. Expect 5–15 minutes on first run for a 6-month
        window across 6 TFs. Acceptable as a one-time startup cost.

        Events go to the bus; attach printer *after* catch_up to keep
        the terminal clean and dump historical events to log.log and
        legs.log via wire_printers(..., dump_catchup=True).

        Returns the number of events published.
        """
        # 1. Build per-TF full-window slices and the timestamp index.
        #    slices[(sym, tf)] = bars sorted ascending
        #    closes_by_sym[sym] = sorted list of (utc_time, tf)
        slices: dict[tuple[str, str], tuple] = {}
        closes_by_sym: dict[str, list[tuple[datetime, str]]] = defaultdict(list)

        for (sym, tf), w in self.layer.windows.items():
            bars = w.bars()                # FULL window — no cap
            if len(bars) < 3:
                continue
            slices[(sym, tf)] = bars
            for c in bars:
                closes_by_sym[sym].append((c.utc_time, tf))

        if not closes_by_sym:
            log.info("catch_up: nothing to replay")
            return 0

        total_events = 0

        # 2. Per symbol: walk timestamps in chronological order.
        for sym, entries in closes_by_sym.items():
            entries.sort(key=lambda e: (e[0], e[1]))
            log.info("catch_up  sym=%s  timestamps=%d  span=%s .. %s",
                     sym, len(entries),
                     entries[0][0].isoformat(), entries[-1][0].isoformat())

            # Group consecutive entries by timestamp → set of dirty TFs at t.
            i = 0
            n_steps = 0
            while i < len(entries):
                t = entries[i][0]
                dirty: set[str] = set()
                while i < len(entries) and entries[i][0] == t:
                    dirty.add(entries[i][1])
                    i += 1

                # For each dirty TF, snapshot up to t from its slice.
                # NO GATE — any TF with ≥ 3 bars up to t is analysed.
                snap: dict[str, tuple] = {}
                for tf in dirty:
                    bars = slices[(sym, tf)]
                    j = bisect.bisect_right(bars, t, key=lambda c: c.utc_time)
                    up_to = bars[:j]
                    if len(up_to) >= 3:
                        snap[tf] = up_to

                if not snap:
                    continue

                before = len(self.bus.replay())
                self.layer_0.step(sym, t, snap)
                new_events = len(self.bus.replay()) - before
                total_events += new_events
                n_steps += 1

                if n_steps % 500 == 0:
                    log.info("catch_up  progress  sym=%s  step=%d  events=%d",
                             sym, n_steps, total_events)

            log.info("catch_up  done  sym=%s  steps=%d", sym, n_steps)

        log.info("catch_up done  events=%d", total_events)
        return total_events

    # ── start (live wiring) ──────────────────────────────────
    def start(self) -> None:
        wire_analysis_arrival(self.layer, self)
        log.info("analysis started  windows=%d", len(self.layer.windows))

    # ── introspection ────────────────────────────────────────
    def event_log(self) -> list[Event]:
        return self.bus.replay()


# ═══════════════════════════════════════════════════════════════════
# convenience constructor
# ═══════════════════════════════════════════════════════════════════

def build_analysis(layer: DataLayer, *,
                   listeners: list[Callable[[EventBus], None]] | None = None,
                   strict_warmup: bool = True) -> Analysis:
    analysis = Analysis(layer, listeners=listeners)
    analysis.warm_up(strict=strict_warmup)
    return analysis


__all__ = [
    "Analysis", "WarmupError", "build_analysis",
    "MIN_BARS_BY_TF", "WARMUP_DAYS_BY_TF", "DEFAULT_WARMUP_DAYS",
]