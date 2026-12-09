# src/pipeline/access.py
"""
Single entry point for market data — closed bars only.

    layer = bootstrap(conn, mw, symbols=["XAUUSDm"], months=3)

    # ── one-liners (analysis-facing) ────────────────────────────
    layer.bars("XAUUSDm", "1h")               # closed bars, all history
    layer.bars("XAUUSDm", "1h", as_of=T)      # no lookahead past T
    layer.last("XAUUSDm", "1h")               # most recent closed bar
    layer.snapshot("XAUUSDm", as_of=T, tfs={"1m","5m"})  # dirty TFs only
    layer.reconcile("XAUUSDm")                # truth-maintenance sweep

    # ── one-liner to wire analysis ──────────────────────────────
    wire_analysis_arrival(layer, analysis)    # arrival-driven, per-TF
    # wire_analysis(layer, analysis)          # legacy, per-(sym,tf) on_bar

Logging: src/logs/pipeline.log + stderr, configured by src/pipeline/__init__.py.
"""
from __future__ import annotations

import logging
import time as _time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Sequence

from src.data_structures.structures import Candle
from src.interface.connection import Connection
from src.interface.marketwatch import MarketWatch
from src.pipeline.fetch import Fetcher, LiveFeed
from src.pipeline.settings import FALLBACK_SYMBOL, FETCH_TFS, TF_MINUTES
from src.pipeline.window import (
    Window, ReconcileReport, DEFAULT_DEPTH, depth_for,
)

log = logging.getLogger(__name__)

_VALID_TFS = frozenset(TF_MINUTES)


# ═══════════════════════════════════════════════════════════════════
# MarketData
# ═══════════════════════════════════════════════════════════════════

class MarketData:
    """Cache over Fetcher. Owns MarketWatch (for universe), never a Connection."""

    def __init__(self, marketwatch: MarketWatch, default_months: int = 3,
                 workers: int = 1):
        if default_months <= 0:
            raise ValueError(f"default_months must be > 0, got {default_months}")
        self._mw = marketwatch
        self._default_months = default_months
        self._workers = workers
        self._cache: dict[tuple[str, str, int], list[Candle]] = {}

    def get(self, symbol: str, tf: str = "5m",
            months: int | None = None, refresh: bool = False) -> list[Candle]:
        self._validate(symbol, tf, months)
        months = months or self._default_months
        key = (symbol, tf, months)
        if not refresh and key in self._cache:
            log.debug("get HIT      symbol=%s  tf=%-3s  months=%d", symbol, tf, months)
            return self._cache[key]
        log.debug("get MISS     symbol=%s  tf=%-3s  months=%d", symbol, tf, months)
        fresh = self._fetch_symbol(symbol, months, tfs=(tf,))
        bars = [c for c in fresh if c.timeframe == tf]
        self._cache[key] = bars
        return bars

    def get_multi(self, symbol: str, timeframes: Sequence[str],
                  months: int | None = None, refresh: bool = False,
                  ) -> dict[str, list[Candle]]:
        self._validate(symbol, timeframes[0] if timeframes else "1m", months)
        months = months or self._default_months
        missing = [tf for tf in timeframes
                   if refresh or (symbol, tf, months) not in self._cache]
        if missing:
            log.info("get_multi MISS  symbol=%s  months=%d  tfs=%s",
                     symbol, months, missing)
            fresh = self._fetch_symbol(symbol, months, tfs=tuple(missing))
            for tf in missing:
                self._cache[(symbol, tf, months)] = [
                    c for c in fresh if c.timeframe == tf
                ]
        else:
            log.info("get_multi HIT   symbol=%s  months=%d  tfs=%s",
                     symbol, months, list(timeframes))
        return {tf: self._cache[(symbol, tf, months)] for tf in timeframes}

    def get_last(self, symbol: str, tf: str = "5m",
                 months: int | None = None) -> Candle | None:
        bars = self.get(symbol, tf, months)
        return bars[-1] if bars else None

    def get_universe(self, tf: str = "5m", months: int | None = None,
                     refresh: bool = False) -> dict[str, list[Candle]]:
        months = months or self._default_months
        symbols = self._mw.tradable_symbols() or [FALLBACK_SYMBOL]
        log.info("get_universe    tf=%s  months=%d  symbols=%d",
                 tf, months, len(symbols))
        return {s: self.get(s, tf, months, refresh=refresh) for s in symbols}

    def clear_cache(self) -> None:
        n = len(self._cache)
        self._cache.clear()
        log.info("cache cleared   dropped=%d", n)

    def cache_info(self) -> dict:
        return {
            "entries": len(self._cache),
            "total_candles": sum(len(c) for c in self._cache.values()),
            "keys": list(self._cache.keys()),
        }

    def _fetch_symbol(self, symbol: str, months: int,
                      tfs: tuple[str, ...]) -> list[Candle]:
        fetcher = Fetcher(months=months, workers=self._workers)
        return fetcher.fetch_symbol(symbol, tfs=tfs)

    @staticmethod
    def _validate(symbol: str, tf: str, months: int | None) -> None:
        if not symbol:
            raise ValueError("symbol cannot be empty")
        if tf not in _VALID_TFS:
            raise ValueError(f"unknown timeframe {tf!r}, known: {sorted(_VALID_TFS)}")
        if months is not None and months <= 0:
            raise ValueError(f"months must be > 0, got {months}")


# ═══════════════════════════════════════════════════════════════════
# DataLayer — the analysis-facing façade
# ═══════════════════════════════════════════════════════════════════

@dataclass
class DataLayer:
    """
    Bag of resources + one-liner accessors.

    Every reader supports `as_of: datetime | None`. When supplied, only
    facts at or before `as_of` are visible. No lookahead, ever.
    """

    md:      MarketData
    fetcher: Fetcher
    feed:    LiveFeed
    windows: dict[tuple[str, str], Window] = field(default_factory=dict)

    # ── one-liners ───────────────────────────────────────────────
    def bars(self, symbol: str, tf: str,
             *, as_of: datetime | None = None) -> tuple[Candle, ...]:
        """Closed bars for (symbol, tf), optionally truncated to as_of."""
        w = self.windows.get((symbol, tf))
        if w is None:
            return ()
        return w.bars(as_of=as_of)

    def last(self, symbol: str, tf: str,
             *, as_of: datetime | None = None) -> Candle | None:
        """Most recent closed bar, optionally as_of."""
        bars = self.bars(symbol, tf, as_of=as_of)
        return bars[-1] if bars else None

    def snapshot(self, symbol: str,
                 *, as_of: datetime | None = None,
                 tfs: set[str] | None = None,
                 ) -> dict[str, tuple[Candle, ...]]:
        """
        As-of view for one symbol across TFs.

        tfs: if given, ONLY these timeframes are returned. TFs not in the set
             are absent — not returned as stale. This is what the arrival-
             driven scheduler uses: pass the TFs whose bar just closed.
        """
        out: dict[str, tuple[Candle, ...]] = {}
        for (sym, tf), w in self.windows.items():
            if sym != symbol:
                continue
            if tfs is not None and tf not in tfs:
                continue
            out[tf] = w.bars(as_of=as_of)
        return out

    # ── legacy accessors (kept for compatibility) ────────────────
    def window(self, symbol: str, tf: str) -> Window | None:
        return self.windows.get((symbol, tf))

    # ── truth maintenance ────────────────────────────────────────
    def reconcile(self, symbol: str, tf: str | None = None,
                  months: int | None = None,
                  *, as_of: datetime | None = None,
                  ) -> dict[str, ReconcileReport]:
        """
        Fetch authoritative history and reconcile each window.
        Authoritative wins. With as_of, only bars closed ≤ as_of are used.

        After reconcile, the feed's next_index is bumped to stay ahead of
        whatever the reconciled window ends at.
        """
        reports: dict[str, ReconcileReport] = {}
        tfs = [tf] if tf else [t for (s, t) in self.windows if s == symbol]
        for t in tfs:
            w = self.windows.get((symbol, t))
            if w is None:
                continue
            authoritative = self.md.get(symbol, t, months=months, refresh=True)
            authoritative = [c for c in authoritative if c.tick_volume > 0]
            if as_of is not None:
                authoritative = [c for c in authoritative if c.utc_time <= as_of]
            reports[t] = w.reconcile_with(authoritative)
            log.info("reconcile %s %s  %s", symbol, t, reports[t].summary())

            # Re-seed the feed index so live bars stay ahead of the window.
            if w.last is not None:
                self.feed._next_index[(symbol, t)] = w.last.index + 1
                log.info("reconcile re-seed  %s %s  next_index=%d",
                         symbol, t, w.last.index + 1)
        return reports


# ═══════════════════════════════════════════════════════════════════
# bootstrap
# ═══════════════════════════════════════════════════════════════════

def bootstrap(
    conn: Connection,
    mw: MarketWatch,
    symbols: list[str] | None = None,
    tfs: tuple[str, ...] = FETCH_TFS,
    months: int = 3,
    depth: int | dict[str, int] = 500,
    workers: int = 4,
    poll_interval_s: float = 1.0,
    snapshot_dir: str | None = None,
    as_of: datetime | None = None,
    attach_live: bool = True,
) -> DataLayer:
    """
    Backfill history, build windows, attach live feed. Does NOT own conn.

    depth:           int (applied to every TF) OR dict[str, int] keyed by TF.
                     When a dict, each TF gets its own depth (from
                     DEPTH_BY_TF by default in main.py).
    snapshot_dir:    optional directory for window snapshots (resume support).
    as_of:           optional cap. If set, bootstrap stops at as_of and does
                     not attach the live feed (replay mode).

    Contract:
        • bootstrap subscribes w.push to the feed for every (symbol, tf).
        • bootstrap seeds feed._last_unix and feed._next_index from each
          reconciled window, so the first live bar continues from backfill.
        • It does NOT wire analysis — call wire_analysis_arrival(layer,
          analysis) separately, after constructing your Analysis instance.
    """
    symbols = list(symbols) if symbols else [FALLBACK_SYMBOL]

    md      = MarketData(mw, default_months=months, workers=workers)
    fetcher = Fetcher(months=months, workers=workers)
    feed    = LiveFeed(fetcher, poll_interval_s=poll_interval_s)

    log.info("bootstrap start  symbols=%s  tfs=%s  months=%d  depth=%s  as_of=%s",
             symbols, list(tfs), months, depth, as_of)

    # 1. backfill (authoritative)
    for sym in symbols:
        t0 = _time.time()
        md.get_multi(sym, tfs, months=months)
        log.info("backfill done    symbol=%s  elapsed=%.2fs", sym, _time.time() - t0)

    # 2. build windows — reconcile against authoritative backfill
    windows: dict[tuple[str, str], Window] = {}
    for sym in symbols:
        for tf in tfs:
            d = depth_for(tf) if isinstance(depth, dict) else depth
            w = Window(depth=d, tf=tf, symbol=sym)

            if snapshot_dir:
                p = Path(snapshot_dir) / f"{sym}_{tf}.json"
                if p.exists():
                    try:
                        w = _load_snapshot(w, p)
                        log.info("snapshot loaded  symbol=%s  tf=%-3s", sym, tf)
                    except Exception:
                        log.exception("snapshot load failed %s %s", sym, tf)

            authoritative = md.get(sym, tf, months=months)
            authoritative = [c for c in authoritative if c.tick_volume > 0]
            if as_of is not None:
                authoritative = [c for c in authoritative if c.utc_time <= as_of]

            report = w.reconcile_with(authoritative)
            windows[(sym, tf)] = w
            log.info("window ready     symbol=%s  tf=%-3s  %s",
                     sym, tf, report.summary())

            if snapshot_dir:
                _save_snapshot(w, Path(snapshot_dir) / f"{sym}_{tf}.json")

    layer = DataLayer(md=md, fetcher=fetcher, feed=feed, windows=windows)

    # 3. replay mode: do NOT attach live feed
    if as_of is not None:
        log.info("bootstrap done (replay)  windows=%d", len(windows))
        return layer

    # 4. live mode: subscribe pushes, seed dedupe + index counter from window
    for (sym, tf), w in windows.items():
        feed.subscribe(sym, tf, w.push)
        last = w.last
        if last is not None:
            feed._last_unix[(sym, tf)] = last.unix_time
            feed.seed_index(sym, tf, last_index=last.index)
            log.info("bootstrap seed  %s %s  last_index=%d  next_index=%d",
                     sym, tf, last.index, last.index + 1)
        else:
            log.warning("bootstrap: window %s %s is empty — no index seed",
                        sym, tf)

    if attach_live:
        feed.attach(conn)
        log.info("bootstrap done   windows=%d  attached=True", len(windows))
    else:
        log.info("bootstrap done   windows=%d  attached=False "
                 "(call feed.attach(conn) after wiring analysis)",
                 len(windows))

    return layer


# ═══════════════════════════════════════════════════════════════════
# wire_analysis_arrival — arrival-driven, per-TF (the real one)
# ═══════════════════════════════════════════════════════════════════

def wire_analysis_arrival(layer: DataLayer, analysis) -> None:
    """
    Fire analysis when a new closed bar enters ANY window.

    Only the TF whose bar just closed is included in that pass. A TF with
    no new closed bar is NOT re-evaluated — it's absent, not stale.

    One pass per closed bar, per TF. Reducers are idempotent, so per-TF
    ticks at the same instant are correct (and cheap) without coalescing.

    Ordering contract:
        bootstrap subscribes w.push FIRST (window updated before analysis).
        wire_analysis_arrival subscribes this driver SECOND.
        LiveFeed invokes all subscribers for a bar synchronously, in
        registration order — so w.push runs before analysis.on_time.

    analysis must expose:
        on_time(symbol: str, as_of: datetime, tfs: set[str]) -> None
    """
    def on_bar_arrived(sym: str, tf: str, candle: Candle) -> None:
        analysis.on_time(sym, candle.utc_time, {tf})

    for (sym, tf), w in layer.windows.items():
        layer.feed.subscribe(
            sym, tf,
            lambda c, s=sym, t=tf: on_bar_arrived(s, t, c),
        )
    log.info("wire_analysis_arrival  subscriptions=%d", len(layer.windows))


# ═══════════════════════════════════════════════════════════════════
# wire_analysis — LEGACY per-(sym,tf) on_bar. Kept for compatibility.
# ═══════════════════════════════════════════════════════════════════

def wire_analysis(layer: DataLayer, analysis) -> None:
    """LEGACY. Subscribe analysis.on_bar to every (symbol, tf) on the feed."""
    for (sym, tf), w in layer.windows.items():
        layer.feed.subscribe(
            sym, tf,
            lambda c, s=sym, t=tf: analysis.on_bar(s, t, c),
        )
    log.info("wire_analysis (legacy)  subscriptions=%d", len(layer.windows))


# ═══════════════════════════════════════════════════════════════════
# SNAPSHOT HELPERS
# ═══════════════════════════════════════════════════════════════════

def _save_snapshot(w: Window, path: Path) -> None:
    import json
    data = {
        "symbol": w.symbol, "tf": w.tf,
        "closed": [_candle_to_dict(c) for c in w.bars()],
        "last_reconcile_unix": w._last_reconcile_unix,
        # Persist the next index so a snapshot-loaded window can reseed the
        # feed counter without needing the raw fetch to carry indices.
        "next_index": (w.last.index + 1) if w.last is not None else 0,
    }
    path.write_text(json.dumps(data))


def _load_snapshot(w: Window, path: Path) -> Window:
    import json
    data = json.loads(path.read_text())
    w._closed.clear()
    for raw in data.get("closed", []):
        w._closed.append(_candle_from_dict(raw))
    w._last_reconcile_unix = int(data.get("last_reconcile_unix", 0))
    w._next_index_seed = int(data.get("next_index", 0))
    return w


def _candle_to_dict(c: Candle) -> dict:
    return {
        "index": c.index, "open_time": c.open_time.isoformat(),
        "symbol": c.symbol, "timeframe": c.timeframe,
        "unix_time": c.unix_time,
        "utc_time": c.utc_time.isoformat(), "ny_time": c.ny_time.isoformat(),
        "open": c.open, "high": c.high, "low": c.low, "close": c.close,
        "tick_volume": c.tick_volume, "source_indices": list(c.source_indices),
    }


def _candle_from_dict(d: dict) -> Candle:
    from datetime import datetime as _dt
    return Candle(
        index=d["index"], open_time=_dt.fromisoformat(d["open_time"]),
        symbol=d["symbol"], timeframe=d["timeframe"],
        unix_time=d["unix_time"],
        utc_time=_dt.fromisoformat(d["utc_time"]),
        ny_time=_dt.fromisoformat(d["ny_time"]),
        open=d["open"], high=d["high"], low=d["low"], close=d["close"],
        tick_volume=d["tick_volume"],
        source_indices=tuple(d.get("source_indices", ())),
    )


__all__ = [
    "MarketData", "DataLayer", "bootstrap",
    "wire_analysis_arrival", "wire_analysis",
]