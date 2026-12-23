# src/analysis/analysis.py
"""
Analysis — closed-bar, forward-only analysis entry point.

CORE TIME RULE
──────────────
At analysis time t, every engine may use only:

    - candles that have closed at or before t;
    - fractals confirmed from those candles;
    - legs, MSS candidates, and consolidation state created at or before t.

The currently forming candle is never analyzed.

HISTORICAL REPLAY
─────────────────
Historical replay uses the same forward-moving model as current operation:

    full six-month historical source
        ↓
    push one closed candle into its rolling Window
        ↓
    Window evicts its oldest candle automatically once full
        ↓
    analyze current Window at that candle's close time
        ↓
    emit fractals, legs, MSS, and consolidation events
        ↓
    move to the next historical candle

The full historical source exists in `layer.historical`, but Layer0 never
receives that full source directly. Layer0 receives only the current rolling
Window snapshot.

CURRENT OPERATION
─────────────────
After replay reaches the newest historical candle, the live feed attaches.
Each newly closed candle follows the same path:

    Window.push(candle)
        ↓
    analysis.on_time(...)
        ↓
    Layer0 / Layer1 / stateful trackers
        ↓
    events

The only difference between replay and current operation is where the next
closed candle comes from:

    replay: historical source list
    current: LiveFeed / MT5

This module owns:
    - EventBus
    - Layer0
    - historical oldest-to-newest replay
    - live closed-bar analysis wiring

This module does not own:
    - fractal, leg, MSS, or consolidation logic;
    - strategy logic;
    - human approval;
    - order execution.
"""
from __future__ import annotations

import logging
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Callable

from src.analysis.events import Event, EventBus
from src.analysis.layer_0 import Layer0
from src.data_structures.structures import Candle
from src.pipeline.access import DataLayer, wire_analysis_arrival


log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# WARMUP POLICY
# ═══════════════════════════════════════════════════════════════════
#
# These are live-operation readiness gates only.
#
# Historical replay deliberately bypasses these values because replay should
# begin as soon as a Window has enough candles for the relevant analysis.
# Fractal detection begins once a Window contains three closed candles.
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
    """Raised when a Window cannot meet live-operation warmup requirements."""


# ═══════════════════════════════════════════════════════════════════
# Analysis
# ═══════════════════════════════════════════════════════════════════

class Analysis:
    """
    Entry point for causal closed-bar analysis.

    Owns:
        - EventBus
        - Layer0
        - chronological historical replay

    Layer0 owns the persistent reducer/tracker state:
        - fractal state
        - leg state
        - MSS trackers
        - Layer1 / consolidation trackers
    """

    def __init__(
        self,
        layer: DataLayer,
        *,
        listeners: list[Callable[[EventBus], None]] | None = None,
    ):
        self.layer = layer
        self.bus = EventBus()
        self.layer_0 = Layer0(self.bus)

        # Listeners may subscribe to events before historical replay.
        #
        # Example future use:
        #   - a historical plan recorder subscribes before catch_up();
        #   - it receives events in chronological historical order;
        #   - it records simulated plans;
        #   - it never calls human_gate() or order.py.
        for factory in listeners or []:
            factory(self.bus)

    # ── warmup: current-operation health check ──────────────────
    def warm_up(self, *, strict: bool = True) -> None:
        """
        Verify that each current rolling Window is sufficiently populated.

        This is intended for operation after historical replay is complete.
        It is not used as a gate inside `catch_up()`, because replay should
        begin once a Window has three closed candles.
        """
        problems: list[str] = []
        now = datetime.now(timezone.utc)

        for (symbol, tf), window in self.layer.windows.items():
            count = len(window)
            required = MIN_BARS_BY_TF.get(tf, 0)

            if count < required:
                problems.append(
                    f"{symbol} {tf}: {count} bars "
                    f"< MIN_BARS_BY_TF={required}"
                )
                continue

            first = window.first
            if first is None:
                continue

            age_days = (now - first.utc_time).days
            min_days = WARMUP_DAYS_BY_TF.get(
                tf,
                DEFAULT_WARMUP_DAYS,
            )

            if age_days < min_days:
                problems.append(
                    f"{symbol} {tf}: oldest bar is {age_days}d old "
                    f"< WARMUP_DAYS_BY_TF={min_days}"
                )

        if not problems:
            log.info("warm_up OK windows=%d", len(self.layer.windows))
            return

        message = "warm_up FAILED:\n  " + "\n  ".join(problems)

        if strict:
            raise WarmupError(message)

        log.warning("%s", message)

    # ── readiness: current-operation gate ───────────────────────
    def _ready_tfs(self, symbol: str) -> set[str]:
        """
        Return timeframes that meet the live-operation minimum-bar gate.

        This is not used during historical replay.
        """
        ready: set[str] = set()

        for (stream_symbol, tf), window in self.layer.windows.items():
            if stream_symbol != symbol:
                continue

            if len(window) >= MIN_BARS_BY_TF.get(tf, 0):
                ready.add(tf)

        return ready

    # ── current closed-bar analysis entry point ─────────────────
    def on_time(
        self,
        symbol: str,
        as_of: datetime,
        tfs: set[str],
    ) -> None:
        """
        Process newly arrived current closed bars.

        This applies normal live warmup requirements. It should be called
        only after Window.push(candle) has already placed the new closed
        candle in its Window.
        """
        ready = self._ready_tfs(symbol)
        allowed_tfs = {tf for tf in tfs if tf in ready}

        if not allowed_tfs:
            return

        snapshot = self.layer.snapshot(
            symbol,
            as_of=as_of,
            tfs=allowed_tfs,
        )

        if not snapshot:
            return

        log.debug(
            "on_time symbol=%s as_of=%s tfs=%s",
            symbol,
            as_of.isoformat(),
            sorted(allowed_tfs),
        )

        self.layer_0.step(symbol, as_of, snapshot)

    # ── historical replay analysis entry point ──────────────────
    def on_replay_time(
        self,
        symbol: str,
        as_of: datetime,
        tfs: set[str],
    ) -> None:
        """
        Process historical replay at time t.

        Unlike `on_time()`, this intentionally does NOT require normal live
        warmup counts. It begins analysis when a rolling Window contains at
        least three closed candles.

        Three candles are needed because the fractal detector evaluates a
        possible swing using:

            left candle
            middle candidate candle
            right candle

        At historical time t, future candles have not been pushed into the
        Window. `as_of` is retained as a second no-lookahead guard.
        """
        snapshot = self.layer.snapshot(
            symbol,
            as_of=as_of,
            tfs=tfs,
        )

        usable_snapshot = {
            tf: bars
            for tf, bars in snapshot.items()
            if len(bars) >= 3
        }

        if not usable_snapshot:
            return

        log.debug(
            "on_replay_time symbol=%s as_of=%s tfs=%s",
            symbol,
            as_of.isoformat(),
            sorted(usable_snapshot),
        )

        self.layer_0.step(symbol, as_of, usable_snapshot)

    # ── catch-up: true rolling historical replay ────────────────
    def catch_up(self) -> int:
        """
        Replay complete historical sources from oldest candle to newest.

        Prerequisite:
            `bootstrap(..., replay_from_history=True, attach_live=False)`

        In that setup:
            - layer.historical contains full fetched historical candle lists;
            - layer.windows exist but begin empty;
            - live feed is not attached yet.

        Replay behavior:
            1. Gather every historical candle across every symbol/timeframe.
            2. Sort candle arrivals by close time.
            3. For a timestamp t, push ALL candles closing at t first.
            4. Let each bounded Window evict its oldest candle if full.
            5. Analyze dirty timeframes using only their current Window data.
            6. Continue until the newest historical closed candle.

        Grouping equal timestamps matters. For example, if 15m, 1h, and 4h
        candles close at 12:00, all three are pushed before analysis begins
        at 12:00. This gives the analysis layer a consistent closed-bar view.

        This is causally safe:
            - future candles are still held only in `layer.historical`;
            - they are not yet inside analysis Windows;
            - Layer0 sees only the rolling Window state at time t.

        Returns:
            Number of events published during replay.
        """
        if not self.layer.historical:
            log.info("catch_up: no historical source is available")
            return 0

        # A controlled replay must start from empty rolling Windows.
        #
        # Starting with already-filled Windows would create mixed state:
        # some future bars would already be visible before their replay time.
        non_empty = [
            f"{symbol}/{tf}={len(window)}"
            for (symbol, tf), window in self.layer.windows.items()
            if len(window) > 0
        ]

        if non_empty:
            raise RuntimeError(
                "catch_up requires empty rolling Windows. "
                "Use bootstrap(..., replay_from_history=True, "
                "attach_live=False). Non-empty windows: "
                + ", ".join(non_empty)
            )

        # Each entry represents one historical candle arriving at its close
        # time. Candle indexes remain unchanged and remain local to their
        # own (symbol, timeframe) stream.
        arrivals: list[tuple[datetime, str, str, Candle]] = []

        for (symbol, tf), candles in self.layer.historical.items():
            if (symbol, tf) not in self.layer.windows:
                log.warning(
                    "catch_up: history exists for %s %s but no Window exists; "
                    "stream skipped",
                    symbol,
                    tf,
                )
                continue

            for candle in candles:
                arrivals.append((
                    candle.utc_time,
                    symbol,
                    tf,
                    candle,
                ))

        if not arrivals:
            log.info("catch_up: historical source contains no candles")
            return 0

        # Stable ordering is important for repeatable replay results.
        arrivals.sort(
            key=lambda item: (
                item[0],          # candle close time
                item[1],          # symbol
                item[2],          # timeframe
                item[3].index,    # local stream order
            )
        )

        log.info(
            "catch_up rolling replay start arrivals=%d span=%s .. %s",
            len(arrivals),
            arrivals[0][0].isoformat(),
            arrivals[-1][0].isoformat(),
        )

        total_events = 0
        timestamp_steps = 0
        analysis_steps = 0
        i = 0

        while i < len(arrivals):
            current_time = arrivals[i][0]

            # A symbol may have one or more timeframe bars closing at this
            # exact timestamp. Store those dirty timeframes here.
            dirty_by_symbol: dict[str, set[str]] = defaultdict(set)

            # ── First: push every bar that closed at current_time ──
            #
            # Window.push() is the sliding mechanism:
            #
            # before depth:
            #     [0], [0, 1], [0, 1, 2], ...
            #
            # after depth:
            #     [1, 2, ..., depth]
            #     [2, 3, ..., depth + 1]
            #
            # The oldest candle evicts automatically because Window uses a
            # deque(maxlen=depth).
            while (
                i < len(arrivals)
                and arrivals[i][0] == current_time
            ):
                _, symbol, tf, candle = arrivals[i]

                window = self.layer.windows[(symbol, tf)]
                window.push(candle)

                dirty_by_symbol[symbol].add(tf)
                i += 1

            # ── Second: analyze after all same-time bars are visible ──
            for symbol, dirty_tfs in dirty_by_symbol.items():
                # Historical replay begins immediately at three closed bars.
                # We do not apply the normal 500/300/etc. live warmup gate.
                ready_tfs = {
                    tf
                    for tf in dirty_tfs
                    if len(self.layer.windows[(symbol, tf)]) >= 3
                }

                if not ready_tfs:
                    continue

                before = len(self.bus.replay())

                self.on_replay_time(
                    symbol=symbol,
                    as_of=current_time,
                    tfs=ready_tfs,
                )

                after = len(self.bus.replay())
                total_events += after - before
                analysis_steps += 1

            timestamp_steps += 1

            if timestamp_steps % 500 == 0:
                log.info(
                    "catch_up progress timestamps=%d/%d "
                    "analysis_steps=%d events=%d at=%s",
                    timestamp_steps,
                    len(arrivals),
                    analysis_steps,
                    total_events,
                    current_time.isoformat(),
                )

        log.info(
            "catch_up rolling replay done timestamps=%d "
            "analysis_steps=%d events=%d",
            timestamp_steps,
            analysis_steps,
            total_events,
        )

        return total_events

    # ── current-operation wiring ─────────────────────────────────
    def start(self) -> None:
        """
        Wire arrival-driven analysis callbacks.

        Normal bootstrap must already have subscribed Window.push() before
        this method is called. In replay mode, use `_prepare_live_feed()`
        below after catch_up() completes, then call this method.
        """
        wire_analysis_arrival(self.layer, self)

        log.info(
            "analysis started windows=%d",
            len(self.layer.windows),
        )

    # ── event introspection ───────────────────────────────────────
    def event_log(self) -> list[Event]:
        """Return the EventBus replay log."""
        return self.bus.replay()


# ═══════════════════════════════════════════════════════════════════
# Live-feed preparation after historical replay
# ═══════════════════════════════════════════════════════════════════

def _prepare_live_feed(layer: DataLayer) -> None:
    """
    Subscribe rolling Windows to the live feed and seed feed continuity.

    This must run only after historical replay completes.

    Historical replay manually called:

        window.push(historical_candle)

    for every historical candle. After replay, each Window contains the
    latest configured rolling context and ends at its most recent historical
    closed candle.

    This function tells LiveFeed:

        - do not re-deliver the last historical candle;
        - assign the next candle index as last.index + 1;
        - push future live closed candles into the same Window.

    Ordering requirement after this function:

        1. Window.push() subscriptions created here.
        2. wire_analysis_arrival(...) subscriptions created second.
        3. feed.attach(conn) created last.

    This means every new live candle enters Window before analysis runs.
    """
    for (symbol, tf), window in layer.windows.items():
        layer.feed.subscribe(symbol, tf, window.push)

        last = window.last
        if last is None:
            log.warning(
                "prepare_live_feed: %s %s has no replayed candle; "
                "cannot seed feed state",
                symbol,
                tf,
            )
            continue

        # These feed fields are already used by bootstrap's normal setup.
        # They preserve candle order and per-timeframe monotone indexes.
        layer.feed._last_unix[(symbol, tf)] = last.unix_time
        layer.feed.seed_index(
            symbol,
            tf,
            last_index=last.index,
        )

        log.info(
            "prepare_live_feed seeded %s %s "
            "last_index=%d next_index=%d last_unix=%d",
            symbol,
            tf,
            last.index,
            last.index + 1,
            last.unix_time,
        )


# ═══════════════════════════════════════════════════════════════════
# Analysis thread lifecycle
# ═══════════════════════════════════════════════════════════════════

def run_analysis_thread(
    *,
    layer: DataLayer,
    conn,
    acc,
    order,
    symbol: str,
    dry_run: bool = True,
    risk_budget: float = 20.0,
    min_rr: float = 1.5,
) -> None:
    """
    Run historical rolling replay, then attach current closed-bar analysis.

    Expected bootstrap setup:

        layer = bootstrap(
            conn,
            mw,
            symbols=[symbol],
            months=6,
            replay_from_history=True,
            attach_live=False,
        )

    Sequence:
        1. Construct Analysis with empty rolling Windows.
        2. Attach event printers BEFORE replay so every replayed event is
           written to log.log / legs.log / mss.log / consolidation.log as
           it is published.
        3. Replay full historical sources oldest → newest.
        4. Windows slide naturally once each reaches configured depth.
        5. Layer0 / Layer1 trackers carry their state across the replay.
        6. Verify post-replay Window readiness.
        7. Subscribe Windows to future live bars and seed indexes.
        8. Subscribe current closed-bar analysis.
        9. Attach the live feed exactly once.

    Important:
        This function does NOT call human_gate() or order.py after replay.

        Historical replay must never create real MT5 orders. A future
        historical-plan recorder may subscribe to the EventBus before
        `catch_up()` and record simulated decisions using historical candle
        prices. A future live plan queue/approval worker can handle current
        events without blocking this analysis thread.

    `acc`, `order`, `dry_run`, `risk_budget`, and `min_rr` remain in this
    function signature to preserve current main.py call sites. They are not
    used until the separate decision-runner and approval-worker components
    are added.
    """
    # Explicitly preserve the existing external interface while preventing
    # accidental one-time post-catch-up order execution.
    del acc, order, dry_run, risk_budget, min_rr

    from src.analysis.printer import wire_printers
    from src.analysis.safe import SafeAnalysis

    try:
        log.info(
            "=== analysis thread started symbol=%s ===",
            symbol,
        )

        analysis = Analysis(layer)

        # ── Printers attach BEFORE replay ──────────────────────
        # dump_catchup=False: the bus is empty at this point, there is
        # nothing buffered to dump.
        # subscribe=True: every event published during catch_up() is
        # written to the four files as it happens, in chronological order.
        wire_printers(
            analysis.bus,
            dump_catchup=False,
            subscribe=True,
        )

        log.info(
            "printers attached (subscribe=True) before catch_up"
        )

        log.info(
            "=== catch_up starting "
            "(rolling historical replay; closed candles only) ==="
        )

        started = time.monotonic()
        event_count = analysis.catch_up()
        elapsed = time.monotonic() - started

        log.info(
            "=== catch_up complete events=%d elapsed=%.2fs ===",
            event_count,
            elapsed,
        )

        # Warmup is meaningful now because Windows contain their final
        # rolling context at the newest historical closed time.
        analysis.warm_up(strict=False)

        # NOTE: Do NOT call wire_printers again here.
        # A second call with subscribe=True would create a second set of
        # live printer objects subscribed to the same bus, and every event
        # would then be written twice to each file.

        # Historical replay controlled Window.push() directly. Now hand
        # future Window updates to the real live feed.
        _prepare_live_feed(layer)

        # SafeAnalysis catches/logs exceptions from current closed-bar work.
        safe = SafeAnalysis(analysis)

        # This wires the analysis callback second, after Window.push()
        # subscriptions created in _prepare_live_feed().
        wire_analysis_arrival(layer, safe)

        # Attach exactly once, after Window and analysis subscriptions exist.
        layer.feed.attach(conn)

        log.info(
            "=== current closed-bar analysis running symbol=%s ===",
            symbol,
        )

    except Exception:
        log.exception("=== analysis thread failed ===")


# ═══════════════════════════════════════════════════════════════════
# Order send helper
# ═══════════════════════════════════════════════════════════════════
#
# Retained for the future approval worker. It is intentionally not called by
# run_analysis_thread() or historical catch_up().
# ═══════════════════════════════════════════════════════════════════

def _send_to_order(plan, order) -> None:
    """
    Send an already approved TradePlan to MT5.

    This helper must be called only by a future live approval worker after:
        - human approval;
        - plan expiry check;
        - current-price check;
        - any duplicate/order-status checks.

    It must never be called during historical replay.
    """
    tp = plan.take_profit[0] if plan.take_profit else None
    comment = f"mss-plan-{plan.side.lower()}-{plan.plan_id}"

    try:
        if plan.side == "BUY":
            result = order.buy_market(
                symbol=plan.symbol,
                volume=plan.lot_size,
                stop_loss=plan.stop_loss,
                take_profit=tp,
                comment=comment,
            )
        elif plan.side == "SELL":
            result = order.sell_market(
                symbol=plan.symbol,
                volume=plan.lot_size,
                stop_loss=plan.stop_loss,
                take_profit=tp,
                comment=comment,
            )
        else:
            log.warning(
                "_send_to_order unknown plan side=%r",
                plan.side,
            )
            return

        log.info(
            "ORDER SENT plan_id=%s side=%s volume=%.2f "
            "stop_loss=%.2f take_profit=%.2f result=%s",
            plan.plan_id,
            plan.side,
            plan.lot_size or 0.0,
            plan.stop_loss or 0.0,
            tp or 0.0,
            result,
        )

    except Exception:
        log.exception(
            "_send_to_order failed plan_id=%s",
            getattr(plan, "plan_id", "?"),
        )


# ═══════════════════════════════════════════════════════════════════
# Convenience constructor
# ═══════════════════════════════════════════════════════════════════

def build_analysis(
    layer: DataLayer,
    *,
    listeners: list[Callable[[EventBus], None]] | None = None,
    strict_warmup: bool = True,
) -> Analysis:
    """
    Construct Analysis for a normal, already-populated Window setup.

    For rolling historical replay, use:

        analysis = Analysis(layer, listeners=[...])
        analysis.catch_up()
        analysis.warm_up(strict=False)

    Do not call this helper before rolling replay because replay Windows
    intentionally begin empty and will fail normal warmup checks.
    """
    analysis = Analysis(layer, listeners=listeners)
    analysis.warm_up(strict=strict_warmup)
    return analysis


__all__ = [
    "Analysis",
    "DEFAULT_WARMUP_DAYS",
    "MIN_BARS_BY_TF",
    "WARMUP_DAYS_BY_TF",
    "WarmupError",
    "build_analysis",
    "run_analysis_thread",
]