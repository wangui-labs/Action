# main.py
import logging
import threading

from src.interface.connection import Connection
from src.interface.marketwatch import MarketWatch
from src.interface.account import Account
from src.interface.position import Position
from src.interface.order import Order

from src.pipeline.access import bootstrap, wire_analysis
from src.pipeline.window import DEPTH_BY_TF, validate
from src.analysis.analysis import Analysis
from src.logic.m_average import DEFAULT_PER_TF_CONFIG
from src.worker.stop_loss import start as start_stop_loss


log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# Safe wrapper — one exception cannot kill the feed loop
# ═══════════════════════════════════════════════════════════════════

class _SafeAnalysis:
    """Wraps Analysis so a raised exception in on_bar is logged, not fatal."""
    def __init__(self, analysis: Analysis):
        self._a = analysis

    def on_bar(self, symbol: str, tf: str, candle) -> None:
        try:
            self._a.on_bar(symbol, tf, candle)
        except Exception:
            log.exception("analysis.on_bar failed  symbol=%s  tf=%s",
                          symbol, tf)


# ═══════════════════════════════════════════════════════════════════
# Stage 0 — config sanity
# ═══════════════════════════════════════════════════════════════════

validate(
    Analysis.MIN_BARS_BY_TF,
    {tf: cfg.slow.period for tf, cfg in DEFAULT_PER_TF_CONFIG.items()},
)
log.info("window depths: %s", DEPTH_BY_TF)


# ═══════════════════════════════════════════════════════════════════
# Stage 1 — connection
# ═══════════════════════════════════════════════════════════════════

conn = Connection()
conn._startup()


# ═══════════════════════════════════════════════════════════════════
# Stage 2 — interface objects
# ═══════════════════════════════════════════════════════════════════

mw    = MarketWatch()
acc   = Account()
pos   = Position()
order = Order()


# ═══════════════════════════════════════════════════════════════════
# Stage 3 — data ingest (build windows, subscribe pushes, DO NOT attach)
# ═══════════════════════════════════════════════════════════════════

layer = bootstrap(
    conn, mw,
    symbols=["XAUUSDm"],
    months=3,
    depth=DEPTH_BY_TF,
    attach_live=False,          # ← attach happens in Stage 5, after wiring
)


# ═══════════════════════════════════════════════════════════════════
# Stage 4 — analysis (wire BEFORE the feed starts firing)
# ═══════════════════════════════════════════════════════════════════

analysis = _SafeAnalysis(Analysis(layer.windows))
wire_analysis(layer, analysis)


# ═══════════════════════════════════════════════════════════════════
# Stage 5 — attach feed (now everything is wired)
# ═══════════════════════════════════════════════════════════════════

layer.feed.attach(conn)
log.info("feed attached    subscriptions=%d", len(layer.windows))


# ═══════════════════════════════════════════════════════════════════
# Stage 6 — wire refreshes
# ═══════════════════════════════════════════════════════════════════

conn.on_tick(pos.refresh)
conn.on_tick(acc.refresh)
conn.on_tick(acc.print_status)


# ═══════════════════════════════════════════════════════════════════
# Stage 7 — workers
# ═══════════════════════════════════════════════════════════════════

stop = threading.Event()
sl = start_stop_loss(mw, stop)


# ═══════════════════════════════════════════════════════════════════
# Stage 8 — run
# ═══════════════════════════════════════════════════════════════════

print(acc.status_line())
try:
    conn.run_loop()
except KeyboardInterrupt:
    pass
finally:
    conn.disconnect()