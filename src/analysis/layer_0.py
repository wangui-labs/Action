# src/analysis/layer_0.py
"""
Layer 0 — closed-bar pipeline orchestrator.

Layer 0 is the stateful orchestration layer. It owns persistent per-stream
state for:

    - fractal reducers;
    - leg reducers;
    - MSS trackers;
    - Layer1, which owns consolidation trackers.

A stream is identified by:

    (symbol, timeframe)

A specific closed candle is identified by:

    (symbol, timeframe, candle.index)

CANDLE WATERMARK
────────────────
Layer 0 records the most recently fully processed candle index for every
(symbol, timeframe) stream.

This prevents duplicate analysis if the same closed candle is delivered more
than once by:

    - duplicated feed callbacks;
    - repeated historical replay calls;
    - accidental duplicate analysis wiring;
    - upstream scheduling errors.

Example:

    ("XAUUSDm", "15m") -> last processed index 4200

If another snapshot arrives whose latest 15m candle is also index 4200,
Layer 0 skips it. No duplicate fractal, leg, MSS, or consolidation events
are produced.

TIME-SAFE PIPELINE
──────────────────
Layer 0 receives a snapshot containing only closed candles available at
analysis time t:

    snap = {
        "15m": tuple[closed candles <= t],
        "4h":  tuple[closed candles <= t],
    }

For each dirty timeframe, processing order is:

    1. analyze_full(current rolling closed-bar snapshot)
    2. step_fractals
    3. step_legs
    4. MSS tracker
    5. Layer1 / consolidation tracker
    6. mark the candle index as processed

Layer 0 does not read Windows directly. It receives the time-safe snapshot
from Analysis/DataLayer.

IMPORTANT
─────────
The watermark prevents reprocessing the same newest candle.

It does not yet prevent analyze_full() from re-reading older candles when
a new candle arrives. True incremental fractal processing remains a future
optimization inside fractals.py.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import TYPE_CHECKING

from src.analysis import structures as s
from src.analysis.layer_1 import Layer1
from src.data_structures.structures import Candle
from src.logic.fractals import FractalState, analyze_full, step_fractals
from src.logic.legs import LegState, step_legs
from src.logic.mss import MSSTracker
from src.pipeline.settings import TF_MINUTES


if TYPE_CHECKING:
    from src.analysis.events import EventBus


log = logging.getLogger(__name__)


class Layer0:
    """
    Per-stream closed-bar analysis orchestrator.

    Persistent state is retained separately for each:

        (symbol, timeframe)

    Layer 1 is also persistent. This matters because Layer 1 owns
    ConsolidationTrackers that must remember:

        - active range;
        - pair watermark;
        - inside candle count;
        - wick-outs;
        - outside-close runs;
        - equilibrium touches.
    """

    def __init__(self, bus: "EventBus"):
        self.bus = bus

        # One fractal reducer state per (symbol, timeframe).
        self._f_states: dict[tuple[str, str], FractalState] = {}

        # One leg reducer state per (symbol, timeframe).
        self._l_states: dict[tuple[str, str], LegState] = {}

        # One forward-moving MSS tracker per (symbol, timeframe).
        self._mss_trackers: dict[tuple[str, str], MSSTracker] = {}

        # Closed-candle duplicate protection.
        #
        # Key:
        #     (symbol, timeframe)
        #
        # Value:
        #     last fully processed Candle.index
        #
        # Full candle identity:
        #     (symbol, timeframe, candle.index)
        self._last_processed_index: dict[tuple[str, str], int] = {}

        # Persistent consolidation orchestrator. It owns one consolidation
        # tracker per enabled symbol/timeframe stream.
        self.layer_1 = Layer1(bus)

    # ══════════════════════════════════════════════════════════
    # Main closed-bar pipeline
    # ══════════════════════════════════════════════════════════
    def step(
        self,
        symbol: str,
        as_of: datetime,
        snap: dict[str, tuple[Candle, ...]],
    ) -> None:
        """
        Process the dirty timeframe snapshots at analysis time `as_of`.

        `snap` contains only closed candles visible at this time.

        Example:

            {
                "15m": (
                    candle_0,
                    candle_1,
                    ...,
                    newest_closed_15m_candle,
                ),
                "4h": (
                    candle_0,
                    candle_1,
                    ...,
                    newest_closed_4h_candle,
                ),
            }

        Timeframes absent from `snap` are intentionally skipped. They did
        not receive a newly closed candle and should not be re-analyzed.
        """
        for tf, bars in snap.items():
            # Basic fractal detection requires:
            #
            #   left candle
            #   middle candle under review
            #   right candle
            #
            # So fewer than three candles cannot create a fractal result.
            if len(bars) < 3:
                continue

            key = (symbol, tf)
            current_bar = bars[-1]

            # ── Input validation ──────────────────────────────
            #
            # DataLayer/Window should already ensure this. These checks make
            # an accidental cross-symbol or cross-timeframe routing mistake
            # visible in logs instead of silently processing bad data.
            if current_bar.symbol != symbol or current_bar.timeframe != tf:
                log.warning(
                    "Layer0 input mismatch: step=%s/%s "
                    "current_bar=%s/%s index=%d",
                    symbol,
                    tf,
                    current_bar.symbol,
                    current_bar.timeframe,
                    current_bar.index,
                )
                continue

            # ── Closed-candle watermark ───────────────────────
            previous_index = self._last_processed_index.get(key)

            # The same final closed candle has already completed:
            #
            #   fractals → legs → MSS → consolidation
            #
            # Do not process it again or emit duplicate events.
            if previous_index == current_bar.index:
                log.debug(
                    "Layer0 duplicate skipped: symbol=%s tf=%s index=%d",
                    symbol,
                    tf,
                    current_bar.index,
                )
                continue

            # Normal replay and current closed-bar processing must move
            # forward in candle index for each symbol/timeframe stream.
            #
            # Reconciliation or correction of historical bars requires a
            # dedicated reset/replay process and should not be sent through
            # a currently active Layer 0 state.
            if (
                previous_index is not None
                and current_bar.index < previous_index
            ):
                log.warning(
                    "Layer0 out-of-order candle skipped: "
                    "symbol=%s tf=%s previous_index=%d current_index=%d",
                    symbol,
                    tf,
                    previous_index,
                    current_bar.index,
                )
                continue

            log.debug(
                "Layer0 processing: symbol=%s tf=%s index=%d unix=%d "
                "bars_in_window=%d",
                symbol,
                tf,
                current_bar.index,
                current_bar.unix_time,
                len(bars),
            )

            # ── Tier 1 / Tier 2: fractals and compressed swings ──
            #
            # analyze_full receives the current rolling Window bars only.
            # It cannot see candles after the current analysis time.
            result = analyze_full(bars, verbose=False)

            fractal_state = self._f_states.get(
                key,
                FractalState(),
            )

            fractal_state, fractal_payloads = step_fractals(
                fractal_state,
                result,
            )

            self._f_states[key] = fractal_state

            for payload in fractal_payloads:
                kind = self._kind_for(payload)

                if kind is None:
                    continue

                self._publish(
                    kind=kind,
                    as_of=as_of,
                    symbol=symbol,
                    tf=tf,
                    payload=payload,
                )

            # ── Tier 3: legs ──────────────────────────────────
            #
            # Legs use the clean compressed swing sequence plus the latest
            # closed candle price/time.
            leg_state = self._l_states.get(
                key,
                LegState(),
            )

            bar_seconds = TF_MINUTES[tf] * 60

            leg_state, leg_payloads = step_legs(
                leg_state,
                list(result.compressed),
                current_bar.close,
                current_bar.unix_time,
                symbol=symbol,
                tf=tf,
                bar_seconds=bar_seconds,
            )

            self._l_states[key] = leg_state

            for payload in leg_payloads:
                kind = self._kind_for(payload)

                if kind is None:
                    continue

                self._publish(
                    kind=kind,
                    as_of=as_of,
                    symbol=symbol,
                    tf=tf,
                    payload=payload,
                )

            # ── Tier 4: MSS ───────────────────────────────────
            #
            # MSSTracker is forward-moving and stateful. It receives:
            #
            #   - the newest closed candle;
            #   - compressed swings known at this moment.
            #
            # It does not receive future bars.
            self._emit_mss(
                symbol=symbol,
                tf=tf,
                as_of=as_of,
                current_bar=current_bar,
                compressed_swings=result.compressed,
            )

            # ── Consolidation: Layer 1 ─────────────────────────
            #
            # Layer 1 receives:
            #
            #   current_bar:
            #       The newly closed candle being processed.
            #
            #   pairs:
            #       Ordered SwingPair objects created by fractals from
            #       compressed swings.
            #
            #   candles:
            #       The complete current rolling Window bars. This allows
            #       consolidation to capture durable OHLC snapshots for the
            #       exact pair.start and pair.end swing candles.
            #
            # `bars` is still time-safe: it contains only candles known at
            # this point in historical replay/current closed-bar processing.
            self.layer_1.step(
                symbol=symbol,
                tf=tf,
                as_of=as_of,
                bar=current_bar,
                pairs=tuple(result.pairs),
                candles=bars,
            )

            # ── Advance the watermark only after full success ──
            #
            # If any pipeline stage raises before this line, the candle is
            # not marked complete. The caller may retry after resolving the
            # underlying issue.
            self._last_processed_index[key] = current_bar.index

    # ══════════════════════════════════════════════════════════
    # MSS event mapping
    # ══════════════════════════════════════════════════════════
    def _emit_mss(
        self,
        *,
        symbol: str,
        tf: str,
        as_of: datetime,
        current_bar: Candle,
        compressed_swings,
    ) -> None:
        """
        Advance one persistent MSS tracker using the current closed bar.

        The tracker returns only events that changed state on this bar,
        such as:

            pending
            confirmed
            expired
            invalidated
        """
        key = (symbol, tf)

        tracker = self._mss_trackers.get(key)
        if tracker is None:
            tracker = MSSTracker(
                symbol=symbol,
                tf=tf,
            )
            self._mss_trackers[key] = tracker

        mss_events = tracker.on_bar(
            bar=current_bar,
            swings=compressed_swings,
        )

        for event in mss_events:
            payload = s.MSSDetectedPayload(
                symbol=symbol,
                tf=tf,
                direction=event.direction,
                structure_level=event.structure_level,
                status=event.status,

                reference_price=event.reference_price,
                reference_index=event.reference_index,
                reference_unix=event.reference_unix,

                trigger_price=event.trigger_price,
                trigger_index=event.trigger_index,
                trigger_unix=event.trigger_unix,

                target_price=event.target_price,
                target_index=event.target_index,
                target_unix=event.target_unix,

                created_unix=event.created_unix,
                detected_unix=event.detected_unix,
                detected_index=event.detected_index,

                confirm_price=event.confirm_price,
                confirm_index=event.confirm_index,
                confirm_unix=event.confirm_unix,

                # Kept for MSS payload compatibility while ATR is disabled.
                atr_at_break=event.atr_at_break,

                invalidated_reason=event.invalidated_reason,
            )

            self._publish(
                kind=s.EventKind.MSS_DETECTED.value,
                as_of=as_of,
                symbol=symbol,
                tf=tf,
                payload=payload,
            )

    # ══════════════════════════════════════════════════════════
    # Payload type → EventKind mapping
    # ══════════════════════════════════════════════════════════
    @staticmethod
    def _kind_for(payload) -> str | None:
        """Map a reducer payload type to an EventBus event kind."""
        if isinstance(payload, s.SwingDetectedPayload):
            if payload.compare == "first":
                return s.EventKind.FIRST_SWING_DETECTED.value

            if payload.swing_type == "swing_high":
                return s.EventKind.SWING_HIGH_CONFIRMED.value

            return s.EventKind.SWING_LOW_CONFIRMED.value

        if isinstance(payload, s.CompressedSwingPayload):
            return s.EventKind.COMPRESSED_SWING_FORMED.value

        if isinstance(payload, s.CandidateLegStartedPayload):
            return s.EventKind.CANDIDATE_LEG_STARTED.value

        if isinstance(payload, s.CandidateLegExtendedPayload):
            return s.EventKind.CANDIDATE_LEG_EXTENDED.value

        if isinstance(payload, s.EquilibriumProjectionPayload):
            return s.EventKind.EQUILIBRIUM_PROJECTION.value

        if isinstance(payload, s.LegConfirmedPayload):
            return s.EventKind.LEG_CONFIRMED.value

        if isinstance(payload, s.LegInvalidatedPayload):
            return s.EventKind.LEG_INVALIDATED.value

        if isinstance(payload, s.LegClassifiedPayload):
            return s.EventKind.LEG_CLASSIFIED.value

        if isinstance(payload, s.MSSDetectedPayload):
            return s.EventKind.MSS_DETECTED.value

        return None

    # ══════════════════════════════════════════════════════════
    # EventBus publishing
    # ══════════════════════════════════════════════════════════
    def _publish(
        self,
        *,
        kind: str,
        as_of: datetime,
        symbol: str,
        tf: str,
        payload,
    ) -> None:
        """
        Publish one event to the shared EventBus.

        `as_of` is the closed-bar analysis timestamp. A future refinement
        can pass a trace ID derived from:

            symbol + timeframe + candle index + candle Unix time
        """
        from src.analysis.events import Event

        self.bus.publish(Event(
            kind=kind,
            symbol=symbol,
            tf=tf,
            unix=int(as_of.timestamp()),
            payload=payload,
            trace_id="",
        ))


__all__ = ["Layer0"]
