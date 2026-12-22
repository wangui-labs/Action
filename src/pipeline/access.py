# src/pipeline/access.py
"""
Single entry point for closed market-bar data.

There are two kinds of candle storage:

1. Historical source
   `DataLayer.historical` holds the full fetched historical candle lists.
   It is used only for deliberate oldest-to-newest replay.

2. Rolling analysis windows
   `DataLayer.windows` holds the current bounded working set of closed
   candles for each (symbol, timeframe). This is what Layer0 receives.

Normal startup:
    Historical data is loaded into each Window immediately, keeping only
    the most recent `depth` candles.

Rolling replay startup:
    Historical data is stored in `DataLayer.historical`, but Windows begin
    empty. Analysis.catch_up() pushes one historical candle at a time into
    each Window. Once full, Window automatically evicts its oldest candle.

All inputs and readers use closed candles only. No forming candles are
stored or made visible to analysis.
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
    DEFAULT_DEPTH,
    ReconcileReport,
    Window,
    depth_for,
)


log = logging.getLogger(__name__)

_VALID_TFS = frozenset(TF_MINUTES)


# ═══════════════════════════════════════════════════════════════════
# MarketData
# ═══════════════════════════════════════════════════════════════════
class MarketData:
    """Cache over Fetcher. Owns MarketWatch for universe discovery only."""

    def __init__(
        self,
        marketwatch: MarketWatch,
        default_months: int = 3,
        workers: int = 1,
    ):
        if default_months <= 0:
            raise ValueError(
                f"default_months must be > 0, got {default_months}"
            )

        self._mw = marketwatch
        self._default_months = default_months
        self._workers = workers
        self._cache: dict[tuple[str, str, int], list[Candle]] = {}

    def get(
        self,
        symbol: str,
        tf: str = "5m",
        months: int | None = None,
        refresh: bool = False,
    ) -> list[Candle]:
        """Fetch/cache historical candles for one symbol/timeframe."""
        self._validate(symbol, tf, months)

        months = months or self._default_months
        key = (symbol, tf, months)

        if not refresh and key in self._cache:
            log.debug(
                "get HIT symbol=%s tf=%s months=%d",
                symbol,
                tf,
                months,
            )
            return self._cache[key]

        log.debug(
            "get MISS symbol=%s tf=%s months=%d",
            symbol,
            tf,
            months,
        )

        fetched = self._fetch_symbol(symbol, months, tfs=(tf,))
        bars = [candle for candle in fetched if candle.timeframe == tf]
        self._cache[key] = bars
        return bars

    def get_multi(
        self,
        symbol: str,
        timeframes: Sequence[str],
        months: int | None = None,
        refresh: bool = False,
    ) -> dict[str, list[Candle]]:
        """Fetch/cache historical candles for multiple timeframes."""
        self._validate(
            symbol,
            timeframes[0] if timeframes else "1m",
            months,
        )

        months = months or self._default_months

        missing = [
            tf
            for tf in timeframes
            if refresh or (symbol, tf, months) not in self._cache
        ]

        if missing:
            log.info(
                "get_multi MISS symbol=%s months=%d tfs=%s",
                symbol,
                months,
                missing,
            )

            fetched = self._fetch_symbol(
                symbol,
                months,
                tfs=tuple(missing),
            )

            for tf in missing:
                self._cache[(symbol, tf, months)] = [
                    candle
                    for candle in fetched
                    if candle.timeframe == tf
                ]
        else:
            log.info(
                "get_multi HIT symbol=%s months=%d tfs=%s",
                symbol,
                months,
                list(timeframes),
            )

        return {
            tf: self._cache[(symbol, tf, months)]
            for tf in timeframes
        }

    def get_last(
        self,
        symbol: str,
        tf: str = "5m",
        months: int | None = None,
    ) -> Candle | None:
        """Return the most recent fetched historical closed candle."""
        bars = self.get(symbol, tf, months)
        return bars[-1] if bars else None

    def get_universe(
        self,
        tf: str = "5m",
        months: int | None = None,
        refresh: bool = False,
    ) -> dict[str, list[Candle]]:
        """Return historical candles for all tradable symbols."""
        months = months or self._default_months
        symbols = self._mw.tradable_symbols() or [FALLBACK_SYMBOL]

        log.info(
            "get_universe tf=%s months=%d symbols=%d",
            tf,
            months,
            len(symbols),
        )

        return {
            symbol: self.get(symbol, tf, months, refresh=refresh)
            for symbol in symbols
        }

    def clear_cache(self) -> None:
        """Clear locally cached fetched data."""
        count = len(self._cache)
        self._cache.clear()
        log.info("market-data cache cleared entries=%d", count)

    def cache_info(self) -> dict:
        """Small cache status snapshot for debug output."""
        return {
            "entries": len(self._cache),
            "total_candles": sum(
                len(candles)
                for candles in self._cache.values()
            ),
            "keys": list(self._cache.keys()),
        }

    def _fetch_symbol(
        self,
        symbol: str,
        months: int,
        tfs: tuple[str, ...],
    ) -> list[Candle]:
        fetcher = Fetcher(months=months, workers=self._workers)
        return fetcher.fetch_symbol(symbol, tfs=tfs)

    @staticmethod
    def _validate(
        symbol: str,
        tf: str,
        months: int | None,
    ) -> None:
        if not symbol:
            raise ValueError("symbol cannot be empty")

        if tf not in _VALID_TFS:
            raise ValueError(
                f"unknown timeframe {tf!r}, known: {sorted(_VALID_TFS)}"
            )

        if months is not None and months <= 0:
            raise ValueError(f"months must be > 0, got {months}")


# ═══════════════════════════════════════════════════════════════════
# DataLayer
# ═══════════════════════════════════════════════════════════════════
@dataclass
class DataLayer:
    """
    Analysis-facing market-data container.

    `historical`:
        Full fetched closed-bar sequences for intentional historical replay.
        These lists remain unchanged while replay proceeds.

    `windows`:
        Bounded rolling analysis windows. Analysis engines receive bars from
        these windows, never direct full historical lists.

    No-lookahead rule:
        - During replay, future candles have not been pushed into a Window.
        - Reads can also use `as_of` as a second safety limit.
    """

    md: MarketData
    fetcher: Fetcher
    feed: LiveFeed

    # Full historical source by (symbol, timeframe). Used by replay only.
    historical: dict[tuple[str, str], tuple[Candle, ...]] = field(
        default_factory=dict
    )

    # Current rolling closed-bar view by (symbol, timeframe).
    windows: dict[tuple[str, str], Window] = field(
        default_factory=dict
    )

    # ── Historical source reads ────────────────────────────────
    def history(self, symbol: str, tf: str) -> tuple[Candle, ...]:
        """
        Return complete fetched closed-bar history for one stream.

        Do not pass this directly to Layer0 during replay. The replay driver
        must first push one candle at a time into that stream's Window.
        """
        return self.historical.get((symbol, tf), ())

    # ── Rolling-window reads ───────────────────────────────────
    def bars(
        self,
        symbol: str,
        tf: str,
        *,
        as_of: datetime | None = None,
    ) -> tuple[Candle, ...]:
        """
        Return closed candles currently held in the rolling Window.

        With `as_of`, return only candles whose close time is at or before
        that time. During real rolling replay, future bars are absent from
        the Window anyway; `as_of` remains an explicit safety guard.
        """
        window = self.windows.get((symbol, tf))
        if window is None:
            return ()
        return window.bars(as_of=as_of)

    def last(
        self,
        symbol: str,
        tf: str,
        *,
        as_of: datetime | None = None,
    ) -> Candle | None:
        """Return the latest visible closed candle for one stream."""
        bars = self.bars(symbol, tf, as_of=as_of)
        return bars[-1] if bars else None

    def snapshot(
        self,
        symbol: str,
        *,
        as_of: datetime | None = None,
        tfs: set[str] | None = None,
    ) -> dict[str, tuple[Candle, ...]]:
        """
        Return the current rolling-window view for one symbol.

        If `tfs` is supplied, only those timeframes are returned. This lets
        the arrival driver process only timeframes whose candles just closed.

        `as_of` prevents reads beyond the current analysis time.
        """
        output: dict[str, tuple[Candle, ...]] = {}

        for (stream_symbol, tf), window in self.windows.items():
            if stream_symbol != symbol:
                continue
            if tfs is not None and tf not in tfs:
                continue

            output[tf] = window.bars(as_of=as_of)

        return output

    # ── Compatibility accessor ─────────────────────────────────
    def window(self, symbol: str, tf: str) -> Window | None:
        """Return one rolling window."""
        return self.windows.get((symbol, tf))

    # ── Truth maintenance ───────────────────────────────────────
    def reconcile(
        self,
        symbol: str,
        tf: str | None = None,
        months: int | None = None,
        *,
        as_of: datetime | None = None,
    ) -> dict[str, ReconcileReport]:
        """
        Reconcile currently loaded rolling Windows with authoritative history.

        This is for normal operation. It should not run while a controlled
        historical replay is feeding Windows one candle at a time.
        """
        reports: dict[str, ReconcileReport] = {}

        timeframes = (
            [tf]
            if tf
            else [
                timeframe
                for stream_symbol, timeframe in self.windows
                if stream_symbol == symbol
            ]
        )

        for timeframe in timeframes:
            window = self.windows.get((symbol, timeframe))
            if window is None:
                continue

            authoritative = self.md.get(
                symbol,
                timeframe,
                months=months,
                refresh=True,
            )

            authoritative = [
                candle
                for candle in authoritative
                if candle.tick_volume > 0
            ]

            if as_of is not None:
                authoritative = [
                    candle
                    for candle in authoritative
                    if candle.utc_time <= as_of
                ]

            reports[timeframe] = window.reconcile_with(authoritative)

            log.info(
                "reconcile %s %s %s",
                symbol,
                timeframe,
                reports[timeframe].summary(),
            )

            if window.last is not None:
                self.feed._next_index[(symbol, timeframe)] = (
                    window.last.index + 1
                )

        return reports


# ═══════════════════════════════════════════════════════════════════
# Bootstrap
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
    replay_from_history: bool = False,
) -> DataLayer:
    """
    Fetch history, build DataLayer, optionally attach the live feed.

    Normal startup:
        replay_from_history=False

        Historical candles are reconciled directly into each bounded Window.
        The Window retains only its most recent `depth` candles.

    Rolling replay startup:
        replay_from_history=True

        Full historical candles are stored in `DataLayer.historical`.
        Each Window starts empty. Analysis.catch_up() must feed historical
        candles oldest-to-newest using Window.push(candle).

        `attach_live` is forced off in replay setup. Attach live feed only
        after replay has reached the latest historical closed candle.

    `as_of`:
        Optional historical cap. Only bars whose UTC close time is at or
        before `as_of` are included in the historical source.
    """
    symbols = list(symbols) if symbols else [FALLBACK_SYMBOL]

    market_data = MarketData(
        mw,
        default_months=months,
        workers=workers,
    )
    fetcher = Fetcher(months=months, workers=workers)
    feed = LiveFeed(fetcher, poll_interval_s=poll_interval_s)

    if replay_from_history and attach_live:
        log.warning(
            "bootstrap replay_from_history=True forces attach_live=False; "
            "attach the feed after Analysis.catch_up() completes"
        )
        attach_live = False

    log.info(
        "bootstrap start symbols=%s tfs=%s months=%d depth=%s "
        "as_of=%s replay_from_history=%s attach_live=%s",
        symbols,
        list(tfs),
        months,
        depth,
        as_of,
        replay_from_history,
        attach_live,
    )

    # ── 1. Fetch/caches authoritative historical source ────────
    for symbol in symbols:
        started = _time.monotonic()

        market_data.get_multi(
            symbol,
            tfs,
            months=months,
        )

        log.info(
            "backfill done symbol=%s elapsed=%.2fs",
            symbol,
            _time.monotonic() - started,
        )

    # ── 2. Build full history source + rolling Windows ─────────
    historical: dict[tuple[str, str], tuple[Candle, ...]] = {}
    windows: dict[tuple[str, str], Window] = {}

    for symbol in symbols:
        for tf in tfs:
            window_depth = (
                depth_for(tf)
                if isinstance(depth, dict)
                else depth
            )

            window = Window(
                depth=window_depth,
                tf=tf,
                symbol=symbol,
            )

            # Snapshot loading is meaningful for normal startup. For a
            # controlled oldest-to-newest replay, begin from empty windows.
            if snapshot_dir and not replay_from_history:
                path = Path(snapshot_dir) / f"{symbol}_{tf}.json"

                if path.exists():
                    try:
                        window = _load_snapshot(window, path)
                        log.info(
                            "snapshot loaded symbol=%s tf=%s",
                            symbol,
                            tf,
                        )
                    except Exception:
                        log.exception(
                            "snapshot load failed symbol=%s tf=%s",
                            symbol,
                            tf,
                        )

            full_history = market_data.get(
                symbol,
                tf,
                months=months,
            )

            # Preserve only valid closed bars in the replay source.
            full_history = [
                candle
                for candle in full_history
                if candle.tick_volume > 0
            ]

            if as_of is not None:
                full_history = [
                    candle
                    for candle in full_history
                    if candle.utc_time <= as_of
                ]

            # Store complete immutable fetched source.
            historical[(symbol, tf)] = tuple(full_history)

            if replay_from_history:
                # Leave this Window empty. catch_up() feeds it incrementally.
                log.info(
                    "replay source ready symbol=%s tf=%s bars=%d depth=%d",
                    symbol,
                    tf,
                    len(full_history),
                    window.depth,
                )
            else:
                # Preserve existing normal behavior: fill the Window now.
                report = window.reconcile_with(full_history)

                log.info(
                    "window ready symbol=%s tf=%s %s",
                    symbol,
                    tf,
                    report.summary(),
                )

                if snapshot_dir:
                    _save_snapshot(
                        window,
                        Path(snapshot_dir) / f"{symbol}_{tf}.json",
                    )

            windows[(symbol, tf)] = window

    layer = DataLayer(
        md=market_data,
        fetcher=fetcher,
        feed=feed,
        historical=historical,
        windows=windows,
    )

    # ── 3. Replay setup ends here ───────────────────────────────
    if replay_from_history:
        log.info(
            "bootstrap done replay-ready windows=%d history_streams=%d",
            len(windows),
            len(historical),
        )
        return layer

    # ── 4. Normal operation: subscribe Window pushes and seed feed ──
    for (symbol, tf), window in windows.items():
        feed.subscribe(symbol, tf, window.push)

        last = window.last
        if last is None:
            log.warning(
                "bootstrap: Window %s %s is empty; cannot seed feed index",
                symbol,
                tf,
            )
            continue

        feed._last_unix[(symbol, tf)] = last.unix_time
        feed.seed_index(
            symbol,
            tf,
            last_index=last.index,
        )

        log.info(
            "bootstrap seed symbol=%s tf=%s last_index=%d next_index=%d",
            symbol,
            tf,
            last.index,
            last.index + 1,
        )

    if attach_live:
        feed.attach(conn)
        log.info("bootstrap done windows=%d attached=True", len(windows))
    else:
        log.info(
            "bootstrap done windows=%d attached=False",
            len(windows),
        )

    return layer


# ═══════════════════════════════════════════════════════════════════
# Arrival-driven analysis wiring
# ═══════════════════════════════════════════════════════════════════
def wire_analysis_arrival(layer: DataLayer, analysis) -> None:
    """
    Call analysis when a newly closed candle enters any rolling Window.

    Ordering requirement:
        1. Window.push must be subscribed first.
        2. This arrival driver must be subscribed second.
        3. LiveFeed invokes subscribers in registration order.

    Therefore the closed candle is already inside its Window before
    analysis.on_time() reads the rolling snapshot.
    """
    def on_bar_arrived(symbol: str, tf: str, candle: Candle) -> None:
        analysis.on_time(symbol, candle.utc_time, {tf})

    for (symbol, tf) in layer.windows:
        layer.feed.subscribe(
            symbol,
            tf,
            lambda candle, s=symbol, t=tf: on_bar_arrived(s, t, candle),
        )

    log.info(
        "wire_analysis_arrival subscriptions=%d",
        len(layer.windows),
    )


def wire_analysis(layer: DataLayer, analysis) -> None:
    """
    Legacy callback wiring.

    Prefer `wire_analysis_arrival()`.
    """
    for (symbol, tf) in layer.windows:
        layer.feed.subscribe(
            symbol,
            tf,
            lambda candle, s=symbol, t=tf: analysis.on_bar(s, t, candle),
        )

    log.info(
        "wire_analysis legacy subscriptions=%d",
        len(layer.windows),
    )


# ═══════════════════════════════════════════════════════════════════
# Snapshot helpers
# ═══════════════════════════════════════════════════════════════════
def _save_snapshot(window: Window, path: Path) -> None:
    """Persist current bounded rolling-window contents."""
    import json

    data = {
        "symbol": window.symbol,
        "tf": window.tf,
        "closed": [_candle_to_dict(candle) for candle in window.bars()],
        "last_reconcile_unix": window._last_reconcile_unix,
        "next_index": (
            window.last.index + 1
            if window.last is not None
            else 0
        ),
    }

    path.write_text(json.dumps(data))


def _load_snapshot(window: Window, path: Path) -> Window:
    """Restore bounded rolling-window contents from a local snapshot."""
    import json

    data = json.loads(path.read_text())

    window._closed.clear()

    for raw in data.get("closed", []):
        window._closed.append(_candle_from_dict(raw))

    window._last_reconcile_unix = int(
        data.get("last_reconcile_unix", 0)
    )
    window._next_index_seed = int(data.get("next_index", 0))

    return window


def _candle_to_dict(candle: Candle) -> dict:
    """Serialize one Candle for a Window snapshot."""
    return {
        "index": candle.index,
        "open_time": candle.open_time.isoformat(),
        "symbol": candle.symbol,
        "timeframe": candle.timeframe,
        "unix_time": candle.unix_time,
        "utc_time": candle.utc_time.isoformat(),
        "ny_time": candle.ny_time.isoformat(),
        "open": candle.open,
        "high": candle.high,
        "low": candle.low,
        "close": candle.close,
        "tick_volume": candle.tick_volume,
        "source_indices": list(candle.source_indices),
    }


def _candle_from_dict(data: dict) -> Candle:
    """Deserialize one Candle from a Window snapshot."""
    from datetime import datetime as _datetime

    return Candle(
        index=data["index"],
        open_time=_datetime.fromisoformat(data["open_time"]),
        symbol=data["symbol"],
        timeframe=data["timeframe"],
        unix_time=data["unix_time"],
        utc_time=_datetime.fromisoformat(data["utc_time"]),
        ny_time=_datetime.fromisoformat(data["ny_time"]),
        open=data["open"],
        high=data["high"],
        low=data["low"],
        close=data["close"],
        tick_volume=data["tick_volume"],
        source_indices=tuple(data.get("source_indices", ())),
    )


__all__ = [
    "DataLayer",
    "MarketData",
    "bootstrap",
    "wire_analysis_arrival",
    "wire_analysis",
]
