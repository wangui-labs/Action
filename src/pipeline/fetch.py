# src/pipeline/fetch.py
"""
Everything that reads bars from MT5: historical (Fetcher) and live (LiveFeed).

    fetcher = Fetcher(months=3)
    raw     = fetcher.fetch(symbol="XAUUSDm", tfs=("1h","4h"))

    feed    = LiveFeed(fetcher)
    feed.seed(w4h, "XAUUSDm", "4h", raw=raw)
    feed.subscribe("XAUUSDm", "4h", w4h.push)
    feed.attach(conn)

Fetcher never imports Connection or MarketWatch. LiveFeed takes a Connection
as an argument to attach(); it does not own one.

Index contract
--------------
Every closed bar has a monotone index per (symbol, tf), assigned when the
bar is first observed:
    • Backfill assigns 0..N-1 (Fetcher._fetch_df).
    • LiveFeed is seeded with the last backfilled index per (symbol, tf)
      and assigns the next one for each new closed bar.
    • Window.push records the assigned index and asserts continuity.

Logging: src/logs/pipeline.log + stderr, configured by src/pipeline/__init__.py.
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
from typing import Callable

import pandas as pd

from src.data_structures.structures import Candle
from src.pipeline.settings import MT5_TIMEFRAME, TF_MINUTES
from src.pipeline.time import TimeConverter

log = logging.getLogger(__name__)

MONTH_S = 30 * 24 * 60 * 60


class FetchError(RuntimeError):
    """Raised when MT5 returns no data or errors during a fetch."""


class Fetcher:
    """Fetch native bars from MT5. Symbol-agnostic: caller passes the symbol."""

    def __init__(self, months: int = 3, workers: int = 1):
        if months <= 0:
            raise ValueError(f"months must be > 0, got {months}")
        if workers < 1:
            raise ValueError(f"workers must be >= 1, got {workers}")
        self.months, self.workers = months, workers
        self._conv = TimeConverter()

    def fetch(
        self,
        symbol: str | None = None,
        tfs: tuple[str, ...] = ("1m", "5m", "15m", "1h", "4h", "D"),
        symbols: list[str] | None = None,
    ) -> dict[str, list[Candle]]:
        if symbol is not None:
            targets = [symbol]
        elif symbols:
            targets = list(symbols)
        else:
            raise ValueError("Fetcher.fetch: pass symbol= or symbols=")

        if self.workers == 1 or len(targets) == 1:
            return {s: self.fetch_symbol(s, tfs=tfs) for s in targets}

        out: dict[str, list[Candle]] = {}
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futs = {pool.submit(self.fetch_symbol, s, tfs): s for s in targets}
            for fut in as_completed(futs):
                sym = futs[fut]
                try:
                    out[sym] = fut.result()
                except Exception as e:
                    log.error("fetch failed  symbol=%s  err=%s", sym, e)
                    raise FetchError(f"fetch failed for {sym}: {e}") from e
        return out

    def fetch_symbol(
        self,
        symbol: str,
        tfs: tuple[str, ...] = ("1m", "5m", "15m", "1h", "4h", "D"),
    ) -> list[Candle]:
        candles: list[Candle] = []
        for tf in tfs:
            candles.extend(self._df_to_candles(self._fetch_df(symbol, tf), symbol, tf))
        return candles

    def _fetch_df(self, symbol: str, tf: str) -> pd.DataFrame:
        import MetaTrader5 as mt5
        if tf not in MT5_TIMEFRAME:
            raise ValueError(f"unsupported tf {tf!r}, known: {sorted(MT5_TIMEFRAME)}")

        self._ensure_symbol(mt5, symbol)
        self._prime_history(mt5, symbol, tf)
        start, end = self._window()

        log.info("fetch start  symbol=%s  tf=%-3s  months=%d", symbol, tf, self.months)

        rates = mt5.copy_rates_range(
            symbol, getattr(mt5, MT5_TIMEFRAME[tf]),
            self._to_dt(start), self._to_dt(end),
        )
        if rates is None:
            log.error("fetch FAIL   symbol=%s  tf=%s  last_error=%s",
                      symbol, tf, mt5.last_error())
            raise FetchError(f"copy_rates_range None for {symbol} {tf}: "
                             f"last_error={mt5.last_error()}")
        if len(rates) == 0:
            log.error("fetch EMPTY  symbol=%s  tf=%s  months=%d",
                      symbol, tf, self.months)
            raise FetchError(f"0 bars for {symbol} {tf}. Open chart, scroll back "
                             f"{self.months} months, retry.")

        log.info("fetch done   symbol=%s  tf=%-3s  bars=%d",
                 symbol, tf, len(rates))

        df = pd.DataFrame(rates)
        df["unix_time"] = df["time"].astype("int64")
        df = (df[["unix_time","open","high","low","close","tick_volume"]]
                .sort_values("unix_time").reset_index(drop=True))
        # Backfill assigns 0..N-1. The Window.slice from reconcile will
        # keep the last `depth` of these; LiveFeed is seeded from the last
        # index in _closed at bootstrap time.
        df.insert(0, "index", df.index)
        return df

    def _df_to_candles(self, df, symbol, tf):
        unixes = df["unix_time"].astype("int64").to_numpy()
        utc_idx = pd.to_datetime(unixes, unit="s", utc=True)
        utc_dt  = utc_idx.to_pydatetime()
        ny_dt   = utc_idx.tz_convert(self._conv.NY).to_pydatetime()
        return [
            Candle(index=int(i), open_time=u, symbol=symbol, timeframe=tf,
                   unix_time=int(x), utc_time=u, ny_time=n,
                   open=float(o), high=float(h), low=float(l), close=float(c),
                   tick_volume=int(v), source_indices=())
            for i, x, u, n, o, h, l, c, v in zip(
                df["index"].to_numpy(), unixes, utc_dt, ny_dt,
                df["open"].to_numpy(), df["high"].to_numpy(),
                df["low"].to_numpy(), df["close"].to_numpy(),
                df["tick_volume"].to_numpy())
        ]

    def _ensure_symbol(self, mt5, symbol: str) -> None:
        # Select first — symbol_info() returns None for symbols not in Market Watch,
        # even if they exist on the account. symbol_select is idempotent.
        if not mt5.symbol_select(symbol, True):
            log.error("symbol_select failed  symbol=%s  last_error=%s",
                    symbol, mt5.last_error())
            raise FetchError(f"MT5 could not select {symbol}: {mt5.last_error()}")

        info = mt5.symbol_info(symbol)
        if info is None:
            log.error("symbol not found after select  symbol=%s", symbol)
            raise FetchError(f"Symbol {symbol!r} not found — case-sensitive.")

    def _prime_history(self, mt5, symbol: str, tf: str) -> None:
        n = (self.months * 30 * 24 * 60) // TF_MINUTES[tf] + 5_000
        _ = mt5.copy_rates_from_pos(symbol, getattr(mt5, MT5_TIMEFRAME[tf]), 0, n)

    def _window(self) -> tuple[int, int]:
        end = int(time.time())
        return end - self.months * MONTH_S, end

    @staticmethod
    def _to_dt(epoch: int) -> datetime:
        return datetime.fromtimestamp(epoch, tz=timezone.utc)


class LiveFeed:
    """
    Polls MT5 for the last *closed* bar of each subscription and pushes it
    to every subscriber for that (symbol, tf).

    Index contract
    --------------
    LiveFeed owns the monotone index counter per (symbol, tf):

        seed_index(sym, tf, last_backfill_index)   # call once at bootstrap
        → next live bar gets last_backfill_index + 1
        → the one after gets last_backfill_index + 2, etc.

    _bar_from still returns Candle(index=-1). The counter is authoritative;
    it is stamped onto every dispatched candle before callbacks fire.

    Dedupe: by unix_time per (symbol, tf). One dispatch per new closed bar.
    Fan-out: every subscriber registered for the (symbol, tf) receives the
    same candle exactly once (grouped by key, not iterated flat).
    """

    def __init__(self, fetcher: Fetcher, poll_interval_s: float = 1.0):
        self.fetcher = fetcher
        self.poll_interval_s = poll_interval_s
        self._conv = fetcher._conv
        self._last_unix: dict[tuple[str, str], int] = {}
        self._next_index: dict[tuple[str, str], int] = {}
        self._subs: list[tuple[str, str, Callable[[Candle], None]]] = []
        self._last_poll_ts = 0.0
        self._attached = False

    # ── index seeding ────────────────────────────────────────
    def seed_index(self, symbol: str, tf: str, last_index: int) -> None:
        """
        Tell the feed the index of the last backfilled bar for (symbol, tf).
        The next live bar for this key gets last_index + 1.
        """
        self._next_index[(symbol, tf)] = last_index + 1
        log.info("seed_index   symbol=%s  tf=%-3s  next_index=%d",
                 symbol, tf, last_index + 1)

    def next_index_for(self, symbol: str, tf: str) -> int | None:
        """Read the counter (None if not seeded). Useful for diagnostics."""
        return self._next_index.get((symbol, tf))

    # ── seeding history ─────────────────────────────────────
    def seed(self, window, symbol: str, tf: str,
             raw: dict[str, list[Candle]] | None = None) -> None:
        if raw is None:
            raw = self.fetcher.fetch(symbol=symbol, tfs=(tf,))
        bars = raw.get(symbol) or []
        window.seed([c for c in bars if c.timeframe == tf])
        if bars:
            self._last_unix[(symbol, tf)] = bars[-1].unix_time
            self.seed_index(symbol, tf, bars[-1].index)
            log.info("seed         symbol=%s  tf=%-3s  bars=%d  last_unix=%d",
                     symbol, tf, len(bars), bars[-1].unix_time)

    def seed_all(self, windows: dict[tuple[str, str], object],
                 raw: dict[str, list[Candle]]) -> None:
        for (sym, tf), window in windows.items():
            self.seed(window, sym, tf, raw=raw)

    # ── subscription ────────────────────────────────────────
    def subscribe(self, symbol: str, tf: str,
                  on_bar: Callable[[Candle], None]) -> None:
        self._subs.append((symbol, tf, on_bar))
        log.info("subscribe    symbol=%s  tf=%-3s  total_subs=%d",
                 symbol, tf, len(self._subs))

    def attach(self, conn) -> None:
        """
        Register poll_once with Connection. Connection.on_tick invokes
        fn(symbol, tick_dict); poll_once ignores both — wrap to match.
        """
        if self._attached:
            return
        conn.on_tick(lambda _sym, _tick: self.poll_once())
        self._attached = True
        log.info("attach       conn.on_tick(poll_once)  subscriptions=%d",
                 len(self._subs))

    # ── polling ─────────────────────────────────────────────
    def poll_once(self, force: bool = False) -> None:
        import MetaTrader5 as mt5
        now = time.time()
        if not force and (now - self._last_poll_ts) < self.poll_interval_s:
            return
        self._last_poll_ts = now

        # Group subscriptions by (symbol, tf) so all callbacks for a bar
        # see the same candle exactly once.
        by_key: dict[tuple[str, str], list] = {}
        for symbol, tf, cb in self._subs:
            by_key.setdefault((symbol, tf), []).append(cb)

        for (symbol, tf), callbacks in by_key.items():
            rates = mt5.copy_rates_from_pos(
                symbol, getattr(mt5, MT5_TIMEFRAME[tf]), 0, 2)
            if rates is None or len(rates) < 2:
                log.debug("poll skip    symbol=%s  tf=%-3s  (no closed bar yet)",
                          symbol, tf)
                continue
            r = rates[-2]                       # last CLOSED bar
            unix = int(r["time"])
            if self._last_unix.get((symbol, tf), 0) >= unix:
                continue
            self._last_unix[(symbol, tf)] = unix

            # ── assign the monotone index from the counter ──
            next_idx = self._next_index.get((symbol, tf))
            if next_idx is None:
                log.error(
                    "poll_once: no seed_index for %s %s — skipping live bar. "
                    "Call feed.seed_index() at bootstrap.", symbol, tf,
                )
                continue
            self._next_index[(symbol, tf)] = next_idx + 1

            candle = self._bar_from(r, symbol, tf)
            candle = replace(candle, index=next_idx)

            log.info("live bar     symbol=%s  tf=%-3s  index=%d  close=%.5f  unix=%d",
                     symbol, tf, next_idx, candle.close, unix)

            for cb in callbacks:
                try:
                    cb(candle)
                except Exception:
                    log.exception("[feed] callback failed for %s %s", symbol, tf)

    def _bar_from(self, r, symbol: str, tf: str) -> Candle:
        unix = int(r["time"])
        utc = self._conv.to_utc(unix)
        return Candle(
            index=-1, open_time=utc, symbol=symbol, timeframe=tf,
            unix_time=unix, utc_time=utc, ny_time=self._conv.to_ny(unix),
            open=float(r["open"]), high=float(r["high"]),
            low=float(r["low"]),  close=float(r["close"]),
            tick_volume=int(r["tick_volume"]), source_indices=())


__all__ = ["Fetcher", "LiveFeed", "FetchError"]