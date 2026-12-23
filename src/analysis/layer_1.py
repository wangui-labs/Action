# src/analysis/layer_1.py
"""
Layer 1 — consolidation orchestration and event mapping.

Layer 1 owns one persistent ConsolidationTracker per allowed:

    (symbol, timeframe)

It does not identify fractals, create swing pairs, or decide trades.

It receives from Layer 0:

    - current closed bar;
    - current ordered SwingPair objects from fractals;
    - current rolling Window candle list.

The candle list is used only to capture durable OHLC snapshots of the two
source candles that created a SwingPair. It does not give consolidation any
future candles because Layer 0 provides only the current rolling Window at
analysis time t.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import TYPE_CHECKING, Any, Optional

from src.analysis import structures as s
from src.data_structures.structures import (
    Candle,
    ConsolidationEvent,
    ConsolidationRecord,
    SwingPair,
)
from src.logic.consolidation import (
    DEFAULT_MIN_BARS_BEFORE_EARLY_EXIT,
    ConsolidationTracker,
)


if TYPE_CHECKING:
    from src.analysis.events import EventBus


log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# Consolidation timeframe filter
# ═══════════════════════════════════════════════════════════════════

CONSOLIDATION_TFS: frozenset[str] = frozenset({"15m", "4h"})


# ═══════════════════════════════════════════════════════════════════
# Consolidation tracker configuration
# ═══════════════════════════════════════════════════════════════════

CONSOLIDATION_PIP_SIZE = 1.0
CONSOLIDATION_MIN_CANDLES_INSIDE = 8
CONSOLIDATION_EXIT_HOLD_BARS = 2
CONSOLIDATION_MAX_CANDIDATE_BARS = 30

# A pair must receive at least this many post-anchor candles before early_exit.
CONSOLIDATION_MIN_BARS_BEFORE_EARLY_EXIT = (
    DEFAULT_MIN_BARS_BEFORE_EARLY_EXIT
)

# ── Per-timeframe width bounds ──────────────────────────────────────
#
# Calibrated from the swing-pair time-in-range regression:
#
#   15m : 25-75  — permissive first pass covering all good 15m bands.
#   4h  : 76-160 — covers the full 4h signal window.
#
# Width values are in the same price-distance units the tracker reports
# as `range_pips` (pip_size = 1.0 here, so price units == range_pips).
CONSOLIDATION_MIN_RANGE_PIPS_BY_TF: dict[str, float] = {
    "15m": 25.0,
    "4h":  76.0,
}

CONSOLIDATION_MAX_RANGE_PIPS_BY_TF: dict[str, float] = {
    "15m": 75.0,
    "4h":  160.0,
}

# Fallbacks for any timeframes added in the future.
CONSOLIDATION_DEFAULT_MIN_RANGE_PIPS = 0.0
CONSOLIDATION_DEFAULT_MAX_RANGE_PIPS = 60.0


class Layer1:
    """
    Consolidation orchestrator.

    One persistent ConsolidationTracker exists per allowed symbol/timeframe.
    The tracker preserves its active candidate, confirmed range, pair
    watermark, and counters between each newly closed candle.
    """

    def __init__(self, bus: "EventBus"):
        self.bus = bus
        self._trackers: dict[tuple[str, str], ConsolidationTracker] = {}

    # ── Tracker construction ────────────────────────────────────
    @staticmethod
    def _make_tracker(
        symbol: str,
        tf: str,
    ) -> ConsolidationTracker:
        min_range = CONSOLIDATION_MIN_RANGE_PIPS_BY_TF.get(
            tf,
            CONSOLIDATION_DEFAULT_MIN_RANGE_PIPS,
        )
        max_range = CONSOLIDATION_MAX_RANGE_PIPS_BY_TF.get(
            tf,
            CONSOLIDATION_DEFAULT_MAX_RANGE_PIPS,
        )

        return ConsolidationTracker(
            symbol=symbol,
            tf=tf,
            pip_size=CONSOLIDATION_PIP_SIZE,
            min_range_pips=min_range,
            max_range_pips=max_range,
            min_candles_inside=CONSOLIDATION_MIN_CANDLES_INSIDE,
            exit_hold_bars=CONSOLIDATION_EXIT_HOLD_BARS,
            max_candidate_bars=CONSOLIDATION_MAX_CANDIDATE_BARS,
            min_bars_before_early_exit=(
                CONSOLIDATION_MIN_BARS_BEFORE_EARLY_EXIT
            ),
        )

    # ── Main entry point ────────────────────────────────────────
    def step(
        self,
        symbol: str,
        tf: str,
        as_of: datetime,
        bar: Candle,
        pairs: tuple[SwingPair, ...],
        *,
        candles: tuple[Candle, ...] = (),
        trace_id: str = "",
    ) -> None:
        """
        Process one newly closed candle and the currently known SwingPairs.

        `candles` is the current rolling Window snapshot. It lets the
        tracker capture full OHLC snapshots for pair.start and pair.end.

        Only allowed consolidation timeframes receive a tracker.
        """
        del as_of  # Event time comes from ConsolidationEvent.at_unix.

        if tf not in CONSOLIDATION_TFS:
            return

        if bar.symbol != symbol or bar.timeframe != tf:
            log.warning(
                "consolidation input mismatch: step=%s/%s bar=%s/%s",
                symbol,
                tf,
                bar.symbol,
                bar.timeframe,
            )
            return

        if candles and (
            candles[-1].index != bar.index
            or candles[-1].unix_time != bar.unix_time
        ):
            log.warning(
                "consolidation candle context mismatch: symbol=%s tf=%s "
                "bar=(idx=%d unix=%d) window_last=(idx=%d unix=%d)",
                symbol,
                tf,
                bar.index,
                bar.unix_time,
                candles[-1].index,
                candles[-1].unix_time,
            )

        key = (symbol, tf)

        tracker = self._trackers.get(key)
        if tracker is None:
            tracker = self._make_tracker(symbol, tf)
            self._trackers[key] = tracker

        events = tracker.on_bar(
            bar,
            pairs,
            candles=candles,
        )

        if events:
            log.debug(
                "consolidation symbol=%s tf=%s bar_idx=%d events=%s",
                symbol,
                tf,
                bar.index,
                [event.kind for event in events],
            )

        for event in events:
            kind = self._kind_for(event.kind)

            if kind is None:
                log.warning(
                    "unknown consolidation event kind ignored: %s",
                    event.kind,
                )
                continue

            payload = self._to_payload(
                symbol=symbol,
                tf=tf,
                event=event,
            )

            self._publish(
                kind=kind,
                event_unix=event.at_unix,
                symbol=symbol,
                tf=tf,
                payload=payload,
                trace_id=trace_id,
            )

    # ── Event to flat payload ────────────────────────────────────
    @staticmethod
    def _to_payload(
        *,
        symbol: str,
        tf: str,
        event: ConsolidationEvent,
    ) -> s.ConsolidationPayload:
        """
        Convert a logic-level ConsolidationEvent into an EventBus payload.

        Logic objects never leave this boundary. The payload remains flat and
        self-contained for printers, plan recorders, and future strategies.
        """
        record: ConsolidationRecord | None = event.record

        # Lifecycle events use the frozen record.
        # pair_checked events use the event's pair-screening fields.
        source = record if record is not None else event

        payload: dict[str, Any] = {
            "symbol": symbol,
            "tf": tf,
            "kind": event.kind,

            # Pair list position at time of screening.
            "pair_index": source.pair_index,
            "pair_label": source.pair_label,

            # Stable pair identity and chronological source swings.
            "pair_id": source.pair_id,
            "pair_order": source.pair_order,

            "pair_start_index": source.pair_start_index,
            "pair_start_unix": source.pair_start_unix,
            "pair_start_price": source.pair_start_price,
            "pair_start_type": source.pair_start_type,

            "pair_end_index": source.pair_end_index,
            "pair_end_unix": source.pair_end_unix,
            "pair_end_price": source.pair_end_price,
            "pair_end_type": source.pair_end_type,

            # Convert data-structure snapshots into flat payload snapshots.
            "pair_start_candle": Layer1._snapshot_payload(
                source.pair_start_candle
            ),
            "pair_end_candle": Layer1._snapshot_payload(
                source.pair_end_candle
            ),
        }

        if event.kind == "pair_checked":
            payload.update(
                range_low=event.range_low,
                range_high=event.range_high,
                range_pips=event.range_pips,
                anchor_index=event.anchor_index,
                anchor_unix=event.anchor_unix,
                check_result=event.check_result,
                reason=event.reason,
            )
            return s.ConsolidationPayload(**payload)

        if record is None:
            # Defensive fallback. Normal started/formed/failed/exited events
            # always contain a ConsolidationRecord.
            return s.ConsolidationPayload(**payload)

        payload.update(
            range_low=record.range_low,
            range_high=record.range_high,
            range_pips=record.range_pips,

            anchor_index=record.anchor_index,
            anchor_unix=record.anchor_unix,

            state=record.state,
            start_index=record.start_index,
            start_unix=record.start_unix,

            candles_inside=record.candles_inside,
            wick_out_count=record.wick_out_count,
            equilibrium_touches=record.equilibrium_touches,
            candles_outside_run=record.candles_outside_run,
            outside_run_side=record.outside_run_side,
            bars_since_start=record.bars_since_start,

            last_price=record.last_price,
            position=record.position,
            zone=record.zone,

            exit_index=record.exit_index,
            exit_unix=record.exit_unix,
            exit_price=record.exit_price,
            exit_direction=record.exit_direction,
            fail_reason=record.fail_reason,
        )

        return s.ConsolidationPayload(**payload)

    @staticmethod
    def _snapshot_payload(snapshot) -> Optional[s.CandleSnapshotPayload]:
        """
        Convert a data-structure CandleSnapshot into a flat payload.

        No import of CandleSnapshot is needed here; the object only needs the
        expected immutable fields.
        """
        if snapshot is None:
            return None

        return s.CandleSnapshotPayload(
            index=snapshot.index,
            unix_time=snapshot.unix_time,
            open=snapshot.open,
            high=snapshot.high,
            low=snapshot.low,
            close=snapshot.close,
            tick_volume=snapshot.tick_volume,
        )

    # ── Event kind mapping ───────────────────────────────────────
    @staticmethod
    def _kind_for(event_kind: str) -> str | None:
        return {
            "pair_checked": (
                s.EventKind.CONSOLIDATION_PAIR_CHECKED.value
            ),
            "started": (
                s.EventKind.CONSOLIDATION_STARTED.value
            ),
            "formed": (
                s.EventKind.CONSOLIDATION_FORMED.value
            ),
            "failed": (
                s.EventKind.CONSOLIDATION_FAILED.value
            ),
            "exited": (
                s.EventKind.CONSOLIDATION_EXITED.value
            ),
        }.get(event_kind)

    # ── EventBus publishing ─────────────────────────────────────
    def _publish(
        self,
        *,
        kind: str,
        event_unix: int,
        symbol: str,
        tf: str,
        payload: s.ConsolidationPayload,
        trace_id: str = "",
    ) -> None:
        """Publish one flat consolidation event."""
        from src.analysis.events import Event

        self.bus.publish(Event(
            kind=kind,
            symbol=symbol,
            tf=tf,
            unix=event_unix,
            payload=payload,
            trace_id=trace_id,
        ))

    # ── Read-only debug inspection ──────────────────────────────
    def tracker_for(
        self,
        symbol: str,
        tf: str,
    ) -> ConsolidationTracker | None:
        """Return the persistent tracker for one stream, if it exists."""
        return self._trackers.get((symbol, tf))

    def active_range(
        self,
        symbol: str,
        tf: str,
    ) -> ConsolidationRecord | None:
        """Return the active candidate/confirmed range, if any."""
        tracker = self._trackers.get((symbol, tf))
        return tracker.active_range if tracker else None


__all__ = [
    "Layer1",

    "CONSOLIDATION_TFS",

    "CONSOLIDATION_PIP_SIZE",
    "CONSOLIDATION_MIN_CANDLES_INSIDE",
    "CONSOLIDATION_EXIT_HOLD_BARS",
    "CONSOLIDATION_MAX_CANDIDATE_BARS",
    "CONSOLIDATION_MIN_BARS_BEFORE_EARLY_EXIT",
    "CONSOLIDATION_MIN_RANGE_PIPS_BY_TF",
    "CONSOLIDATION_MAX_RANGE_PIPS_BY_TF",
    "CONSOLIDATION_DEFAULT_MIN_RANGE_PIPS",
    "CONSOLIDATION_DEFAULT_MAX_RANGE_PIPS",
]