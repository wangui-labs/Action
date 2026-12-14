# main.py
"""
Entry point. Thin orchestrator — wiring lives in the modules it calls.

    Connection → MarketWatch → bootstrap → Analysis → catch_up → wire → run
"""
from log import setup_logging
setup_logging()

import logging
import threading
import time

from src.interface.connection import Connection
from src.interface.marketwatch import MarketWatch
from src.interface.account import Account
from src.interface.position import Position
from src.interface.order import Order

from src.pipeline.access import bootstrap, wire_analysis_arrival
from src.pipeline.window import DEPTH_BY_TF, validate
from src.analysis.analysis import Analysis, MIN_BARS_BY_TF
from src.analysis.printer import wire_printers
from src.analysis.safe import SafeAnalysis
from src.logic.m_average import DEFAULT_PER_TF_CONFIG
from src.worker.stop_loss import start as start_stop_loss


log = logging.getLogger(__name__)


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


# ── Stage 3 — data ingest ───────────────────────────────────
layer = bootstrap(
    conn, mw,
    symbols=SYMBOLS,
    months=6,
    depth=DEPTH_BY_TF,
    attach_live=False,
)


# ── Stage 4 — analysis (silent during catch-up) ─────────────
analysis = Analysis(layer)
analysis.warm_up(strict=False)

log.info("=== catch_up starting (FULL window, no gate) ===")
t0 = time.time()
n_events = analysis.catch_up()
log.info("=== catch_up done  events=%d  elapsed=%.2fs ===",
         n_events, time.time() - t0)

wire_printers(analysis.bus, dump_catchup=True)


# ── Stage 5 — wire live + attach feed ───────────────────────
safe = SafeAnalysis(analysis)
wire_analysis_arrival(layer, safe)
layer.feed.attach(conn)
log.info("feed attached    subscriptions=%d", len(layer.windows))


# ── Stage 6 — wire refreshes ────────────────────────────────
conn.on_tick(pos.refresh)
conn.on_tick(acc.refresh)
conn.on_tick(acc.print_status)


# ── Stage 7 — workers ───────────────────────────────────────
stop = threading.Event()
start_stop_loss(mw, stop)


# ── Stage 8 — run ───────────────────────────────────────────
print(acc.status_line())
try:
    conn.run_loop()
except KeyboardInterrupt:
    pass
finally:
    conn.disconnect()