# src/analysis/test.py
"""
Offline replay harness for the Analysis pipeline.

Replays N months of history bar-by-bar, in chronological order, and
calls Analysis.on_bar(symbol, tf, candle, windows=window_as_of(unix)).

For each replayed bar we build a *temporary* windows dict in which every
TF is seeded with bars whose close time is <= the replayed bar's close
time. That means each historical bar sees only its own past — no
look-ahead. This is the whole point of the harness: an honest replay.

Every timeline entry is one EVENT — one bar of one TF closing. The log
prints an `=== EVENT: … ===` header before each block so each analysis
block is visibly tied to the bar that caused it.

Pip model: pip_size=1.0 (gold). 1 full point == 1 pip. If you replay
another instrument, pass the correct pip_size to Analysis(...).

All output — the ANALYSIS terminal blocks, the SESSN and LIQ lines,
and every analysis.* section logger — is routed to:
    C:\\Users\\user\\Desktop\\Action\\src\\logs\\analysis.log

Run:
    python -m src.analysis.test
"""
from __future__ import annotations

import logging
import os
import sys
from datetime import datetime, timezone

from src.interface.connection import Connection
from src.interface.marketwatch import MarketWatch
from src.pipeline.access import bootstrap
from src.pipeline.window import DEPTH_BY_TF, Window

# Analysis driver + its log routing live in analysis.py
from src.analysis.analysis import Analysis, SECTION_LOGGERS, terminal

# Output types are re-exported by analysis.py, but pull them explicitly
# from structures.py so downstream code never relies on the re-export
from src.analysis.structures import Decision   # type-only, for clarity


# ── Config ────────────────────────────────────────────────────────
SYMBOL   = "XAUUSDm"
MONTHS   = 3
LOG_PATH = r"C:\Users\user\Desktop\Action\src\logs\analysis.log"

REPLAY_LAST_N = 300

TF_ORDER = {"1m": 0, "5m": 1, "15m": 2, "1h": 3, "4h": 4, "D": 5}
TFS = tuple(TF_ORDER.keys())

# Gold: 1 full point == 1 pip
PIP_SIZE = 1.0


# ── Logging ───────────────────────────────────────────────────────
def _setup_logging() -> logging.Logger:
    """
    Route EVERYTHING (root + terminal + analysis.*) to one file.

    Note: `terminal` and `SECTION_LOGGERS` are owned by analysis.py
    (re-exported from structures conceptually), so this function only
    configures levels and propagation — it does not create loggers.
    """
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

    fmt = "%(asctime)s  %(levelname)-7s  %(name)-18s  %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    fh = logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter(fmt, datefmt))

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    root.addHandler(fh)

    # Terminal summary logger (ANALYSIS blocks: BAR / ANALYSIS / SESSN / LIQ / DECIDE)
    terminal.setLevel(logging.INFO)
    terminal.propagate = True

    # Every per-section logger (fractal, mss, ma, fvg, cons, liquidity, profile, …)
    for _name, lg in SECTION_LOGGERS.items():
        lg.setLevel(logging.INFO)
        lg.propagate = True

    # Optional: full MSS scan trace — set MSS_DEBUG=1 to enable
    _mss_level = logging.DEBUG if os.environ.get("MSS_DEBUG") else logging.WARNING
    _mss_log = logging.getLogger("src.logic.mss")
    _mss_log.setLevel(_mss_level)
    _mss_log.propagate = True

    return root


# ── As-of windows builder ─────────────────────────────────────────
class AsOfWindows:
    """
    Pre-sliced views over the full per-TF history.

    For each TF we keep the full tuple of bars once, plus a growing
    index pointer that advances monotonically with the replay clock.
    Because the replay timeline is strictly ascending in unix_time,
    we never need to re-filter a TF's history — we just move the
    pointer forward and seed a fresh Window from history[:idx].
    """

    def __init__(self, windows: dict, depths: dict[str, int]):
        self.history: dict[str, tuple] = {}
        self.pointer: dict[str, int]   = {}
        self.depth:   dict[str, int]   = depths
        self.symbol = SYMBOL

        for tf in TFS:
            w = windows.get((SYMBOL, tf))
            self.history[tf] = tuple(w.bars()) if w is not None else ()
            self.pointer[tf] = 0

    def advance_to(self, unix: int) -> None:
        """Move each TF pointer forward so history[:idx] covers <= unix."""
        for tf in TFS:
            hist = self.history[tf]
            i = self.pointer[tf]
            n = len(hist)
            while i < n and hist[i].unix_time <= unix:
                i += 1
            self.pointer[tf] = i

    def build(self) -> dict:
        """Return a fresh windows dict seeded with each TF's as-of slice."""
        out = {}
        for tf in TFS:
            idx  = self.pointer[tf]
            hist = self.history[tf]
            w = Window(depth=self.depth[tf])
            if idx > 0:
                w.seed(list(hist[:idx]))
            out[(SYMBOL, tf)] = w
        return out


# ── Main ──────────────────────────────────────────────────────────
def main() -> int:
    _setup_logging()
    log = logging.getLogger("replay")
    log.info("=" * 78)
    log.info("REPLAY START  symbol=%s  months=%d  replay_last_n=%d  pip_size=%.4f",
             SYMBOL, MONTHS, REPLAY_LAST_N, PIP_SIZE)
    log.info("=" * 78)

    # ── 1. Connection ────────────────────────────────────────────
    conn = Connection()
    conn._startup()
    log.info("connection ok  connected=%s", getattr(conn, "connected", "?"))

    # ── 2. Bootstrap windows ─────────────────────────────────────
    mw = MarketWatch()
    layer = bootstrap(
        conn, mw,
        symbols=[SYMBOL],
        months=MONTHS,
        depth=DEPTH_BY_TF,
    )
    windows = layer.windows
    log.info("bootstrap done  windows=%d", len(windows))

    for (sym, tf), w in sorted(windows.items(), key=lambda kv: kv[0][1]):
        bars = w.bars()
        log.info("window  %-8s %-3s  bars=%-6d  first=%s  last=%s",
                 sym, tf, len(bars),
                 bars[0].ny_time  if bars else "-",
                 bars[-1].ny_time if bars else "-")

    # ── 3. Build the global replay timeline ─────────────────────
    timeline = []  # (unix, tf_rank, tf, candle)
    for tf in TFS:
        w = windows.get((SYMBOL, tf))
        if w is None:
            continue
        bars = w.bars()
        if not bars:
            continue
        slice_ = bars[-REPLAY_LAST_N:]
        for c in slice_:
            timeline.append((c.unix_time, TF_ORDER[tf], tf, c))

    timeline.sort(key=lambda t: (t[0], t[1]))
    log.info("timeline built  events=%d  span=%s..%s",
             len(timeline),
             datetime.fromtimestamp(timeline[0][0],  tz=timezone.utc) if timeline else "-",
             datetime.fromtimestamp(timeline[-1][0], tz=timezone.utc) if timeline else "-")

    if not timeline:
        log.warning("timeline is empty — nothing to replay")
        conn.disconnect()
        return 1

    # ── 4. Build Analysis + sink ────────────────────────────────
    class _LogSink:
        def __init__(self, lg):
            self.lg = lg
            self.n = 0

        def on_setup(self, decision: Decision) -> None:
            self.n += 1
            self.lg.info(
                "SETUP #%d  %-8s %-3s  %-5s  conf=%.2f  entry=%s target=%s stop=%s  | %s",
                self.n, decision.symbol, decision.tf, decision.direction,
                decision.confidence, decision.entry_price,
                decision.target_price, decision.stop_price, decision.reason,
            )

    sink = _LogSink(log)
    analysis = Analysis(windows, sink=sink, pip_size=PIP_SIZE)

    # ── 5. As-of builder ─────────────────────────────────────────
    depths = {tf: windows[(SYMBOL, tf)].depth for tf in TFS
              if (SYMBOL, tf) in windows}
    asof = AsOfWindows(windows, depths)

    # ── 6. Replay ───────────────────────────────────────────────
    replayed = 0
    for unix, _rank, tf, candle in timeline:
        log.info(
            "=== EVENT #%d  %s %s close  %s ===",
            replayed + 1, SYMBOL, tf,
            candle.ny_time.strftime("%Y-%m-%d %H:%M"),
        )
        try:
            asof.advance_to(unix)
            windows_as_of = asof.build()
            analysis.on_bar(SYMBOL, tf, candle, windows=windows_as_of)
            replayed += 1
        except Exception:
            log.exception("replay failed  tf=%s  unix=%s", tf, unix)

        if replayed and replayed % 100 == 0:
            log.info("... replayed %d/%d", replayed, len(timeline))

    # ── 7. Summary ──────────────────────────────────────────────
    log.info("=" * 78)
    log.info("REPLAY DONE  replayed=%d  setups=%d  asof_pointers=%s",
             replayed, sink.n, asof.pointer)
    log.info("=" * 78)

    # ── 8. Close ────────────────────────────────────────────────
    try:
        conn.disconnect()
    except Exception:
        log.exception("disconnect failed")

    print(f"log written → {LOG_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())