# main.py
import logging
import threading
import time
from pathlib import Path

from src.interface.connection import Connection
from src.interface.marketwatch import MarketWatch
from src.interface.account import Account
from src.interface.position import Position
from src.interface.order import Order

from src.pipeline.access import bootstrap, wire_analysis_arrival
from src.pipeline.window import DEPTH_BY_TF, validate
from src.analysis.analysis import Analysis, MIN_BARS_BY_TF
from src.analysis.printer import EventPrinter
from src.logic.m_average import DEFAULT_PER_TF_CONFIG
from src.worker.stop_loss import start as start_stop_loss


log = logging.getLogger(__name__)


class _SafeAnalysis:
    """Wraps Analysis so an exception in on_time is logged, not fatal."""
    def __init__(self, analysis: Analysis):
        self._a = analysis

    def on_time(self, symbol: str, as_of, tfs) -> None:
        try:
            self._a.on_time(symbol, as_of, tfs)
        except Exception:
            log.exception("analysis.on_time failed  symbol=%s  tfs=%s",
                          symbol, sorted(tfs))


# ── Stage 0 — config sanity ─────────────────────────────────
validate(
    MIN_BARS_BY_TF,
    {tf: cfg.slow.period for tf, cfg in DEFAULT_PER_TF_CONFIG.items()},
)
log.info("window depths: %s", DEPTH_BY_TF)


# ── Stage 1 — connection ────────────────────────────────────
SYMBOLS = ["XAUUSDm"]

conn = Connection()
conn._startup()
conn.watch(*SYMBOLS)


# ── Stage 2 — interface objects ─────────────────────────────
mw    = MarketWatch()
acc   = Account()
pos   = Position()
order = Order()


# ── Stage 3 — data ingest (no live attach yet) ──────────────
layer = bootstrap(
    conn, mw,
    symbols=SYMBOLS,
    months=6,
    depth=DEPTH_BY_TF,
    attach_live=False,
)


# ── Stage 4 — analysis (NO printer during catch-up) ─────────
analysis = Analysis(layer)                 # no listeners
analysis.warm_up(strict=False)

# ── Stage 4b — catch-up: replay history, write to log.log ───
LOG_PATH = Path(__file__).resolve().parent / "src" / "analysis" / "log.log"
log.info("=== catch_up starting (max 500 bars/TF) ===")
t0 = time.time()
n_events = analysis.catch_up(max_bars=500)
elapsed = time.time() - t0
log.info("=== catch_up done  events=%d  elapsed=%.2fs ===",
         n_events, elapsed)

# Dump catch-up events to log.log (does not print to terminal)
EventPrinter.from_events(analysis.bus.replay(), path=LOG_PATH)
log.info("catch-up events dumped to %s", LOG_PATH)

# NOW attach the live printer — live events append to the same file
EventPrinter(analysis.bus, path=LOG_PATH)
log.info("printer attached — live events will append to %s", LOG_PATH)


# ── Stage 5 — wire live + attach feed ───────────────────────
safe = _SafeAnalysis(analysis)
wire_analysis_arrival(layer, safe)
layer.feed.attach(conn)
log.info("feed attached    subscriptions=%d", len(layer.windows))


# ── Stage 6 — wire refreshes ────────────────────────────────
conn.on_tick(pos.refresh)
conn.on_tick(acc.refresh)
conn.on_tick(acc.print_status)


# ── Stage 7 — workers ───────────────────────────────────────
stop = threading.Event()
sl = start_stop_loss(mw, stop)


# ── Stage 8 — run ───────────────────────────────────────────
print(acc.status_line())
try:
    conn.run_loop()
except KeyboardInterrupt:
    pass
finally:
    conn.disconnect()