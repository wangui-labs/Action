# main.py
"""
Entry point. Thin orchestrator — wiring lives in the modules it calls.

    Connection → MarketWatch → bootstrap → [analysis thread] → run

The analysis (historical replay + live wiring) runs in a background thread
so the tick loop + SL worker start immediately. The thread target is
`src.analysis.analysis.run_analysis_thread`.

Threading contract:
    • Main thread       — stages 6, 7, 8 (tick refreshes, SL worker, run_loop)
    • Analysis thread   — run_analysis_thread:
                            catch_up → warm_up → printers → live wiring → attach

    feed.attach(conn) is the LAST live-wiring step — so poll_once does
    not fire during catch-up. No live bars enter the window during
    replay. bootstrap MUST use attach_live=False.

    Decision / human_gate / order execution are NOT performed by this
    thread. They belong to a separate approval-worker component that
    subscribes to the EventBus after replay.

DRY_RUN:
    Set DRY_RUN = False to send real orders. While True, the human gate
    prints the plan + prompts the operator — but returns False, so no
    order is sent. Use True for the first runs.
"""
from log import setup_logging
setup_logging()

import logging
import threading

from src.interface.connection import Connection
from src.interface.marketwatch import MarketWatch
from src.interface.account import Account
from src.interface.position import Position
from src.interface.order import Order

from src.pipeline.access import bootstrap
from src.pipeline.window import DEPTH_BY_TF, validate
from src.analysis.analysis import MIN_BARS_BY_TF, run_analysis_thread
from src.logic.m_average import DEFAULT_PER_TF_CONFIG
from src.worker.stop_loss import start as start_stop_loss


log = logging.getLogger(__name__)

# ── Execution flag — True = no orders sent (safe testing) ───
DRY_RUN = True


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
# replay_from_history=True:
#   - fetches the full 6-month historical source into layer.historical
#   - leaves layer.windows EMPTY so catch_up() can replay candle-by-candle
#   - does NOT attach the live feed (attach_live=False)
layer = bootstrap(
    conn, mw,
    symbols=SYMBOLS,
    months=6,
    depth=DEPTH_BY_TF,
    replay_from_history=True,
    attach_live=False,
)


# ── Stage 4/5 — analysis in the background (ONE LINE) ───────
analysis_thread = threading.Thread(
    target=run_analysis_thread,
    kwargs=dict(
        layer=layer, conn=conn, acc=acc, order=order,
        symbol=SYMBOLS[0], dry_run=DRY_RUN,
    ),
    name="analysis",
    daemon=True,
)
analysis_thread.start()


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
    stop.set()