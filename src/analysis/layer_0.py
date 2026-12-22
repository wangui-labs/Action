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

    - a duplicated feed callback;
    - repeated historical replay calls;
    - accidental duplicate analysis wiring;
    - an upstream scheduling error.

Example:

    ("XAUUSDm", "15m") -> last processed index 4200

If another snapshot arrives whose latest 15m candle is also index 4200,
Layer 0 skips it. No duplicate fractal, leg, MSS, or consolidation events
are produced.

The watermark is marked only AFTER all pipeline stages successfully process
the current candle.

TIME-SAFE PIPELINE
──────────────────
Layer0 receives a snapshot containing only closed candles available at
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

Layer0 does not read windows itself. It receives the already time-safe
snapshot from Analysis/DataLayer.

IMPORTANT
─────────
The watermark prevents reprocessing the SAME newest candle.

It does not yet prevent analyze_full() from re-reading older candles when
a NEW candle arrives. True incremental fractal processing is a later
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
    Per-stream analysis orchestrator.

    State is retained separately for each (symbol, timeframe):

        _f_states:
            Fractal reducer state.

        _l_states:
            Leg reducer state.

        _mss_trackers:
            Forward-moving MSS tracker state.

        layer_1:
            Consolidation orchestrator and its per-stream range trackers.

        _last_processed_index:
            Closed-candle watermark preventing duplicate work/events.
    """

    def __init__(self, bus: "EventBus"):
        self.bus = bus

        # Reducer state: one fractal state per symbol/timeframe.
        self._f_states: dict[tuple[str, str], FractalState] = {}

        # Reducer state: one leg state per symbol/timeframe.
        self._l_states: dict[tuple[str, str], LegState] = {}

        # Stateful MSS trackers: one tracker per symbol/timeframe.
        self._mss_trackers: dict[tuple[str, str], MSSTracker] = {}

        # Closed-candle watermark.
        #
        # Key:
        #     (symbol, timeframe)
        #
        # Value:
        #     most recent fully processed Candle.index
        #
        # Candle identity is therefore:
        #     (symbol, timeframe, candle.index)
        #
        # Indexes are monotone within a stream, so one latest index is enough
        # rather than storing an unbounded set of all historical candle IDs.
        self._last_processed_index: dict[tuple[str, str], int] = {}

        # Layer1 is persistent. It owns one ConsolidationTracker per allowed
        # symbol/timeframe and preserves its range state across candles.
        self.layer_1 = Layer1(bus)

    # ══════════════════════════════════════════════════════════
    # Main pipeline entry point
    # ══════════════════════════════════════════════════════════
    def step(
        self,
        symbol: str,
        as_of: datetime,
        snap: dict[str, tuple[Candle, ...]],
    ) -> None:
        """
        Process dirty timeframe snapshots at analysis time `as_of`.

        `snap` contains only closed candles visible at this time:

            {
                "15m": (candle0, candle1, ..., current_closed_candle),
                "4h":  (candle0, candle1, ..., current_closed_candle),
            }

        Timeframes absent from `snap` are intentionally not processed.
        They have no newly closed candle and should not be re-analyzed.

        A timeframe needs at least three candles because fractal detection
        requires left / middle / right candle comparison.
        """
        for tf, bars in snap.items():
            if len(bars) < 3:
                continue

            key = (symbol, tf)
            current_bar = bars[-1]

            # ── Input sanity checks ───────────────────────────
            #
            # DataLayer and Window should already guarantee this. These checks
            # make cross-symbol or cross-timeframe wiring mistakes visible.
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

            # Same candle identity:
            #
            #     (symbol, tf, current_bar.index)
            #
            # has already completed all pipeline stages. Do not repeat work
            # or emit duplicate events.
            if previous_index == current_bar.index:
                log.debug(
                    "Layer0 duplicate skipped: symbol=%s tf=%s index=%d",
                    symbol,
                    tf,
                    current_bar.index,
                )
                continue

            # A lower index after a higher index means this stream is moving
            # backward. Normal operation and normal historical replay must
            # always move forward.
            #
            # Corrected/reconciled historical data is a special case. It must
            # use a controlled reset/replay path rather than being pushed into
            # an already-running Layer0 state.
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

            # ── Tier 1/2: fractals and compressed swings ──────
            #
            # Current implementation calculates the fractal result from the
            # current rolling-window snapshot. The FractalState reducer
            # prevents duplicate event emission.
            #
            # Future performance improvement:
            # Replace analyze_full(bars) with a true incremental fractal
            # tracker that examines only the newest three-candle context.
            result = analyze_full(bars, verbose=False)

            fractal_state = self._f_states.get(key, FractalState())

            fractal_state, fractal_payloads = step_fractals(
                fractal_state,
                result,
            )

            self._f_states[key] = fractal_state

            for payload in fractal_payloads:
                kind = self._kind_for(payload)

                if kind is not None:
                    self._publish(
                        kind=kind,
                        as_of=as_of,
                        symbol=symbol,
                        tf=tf,
                        payload=payload,
                    )

            # ── Tier 3: legs ──────────────────────────────────
            #
            # Legs receive compressed swings and the newly closed candle's
            # close price/time. LegState is persistent across candles.
            leg_state = self._l_states.get(key, LegState())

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

                if kind is not None:
                    self._publish(
                        kind=kind,
                        as_of=as_of,
                        symbol=symbol,
                        tf=tf,
                        payload=payload,
                    )

            # ── Tier 4: MSS ───────────────────────────────────
            #
            # MSSTracker is forward-moving. It receives:
            #
            #   - the one current closed candle;
            #   - compressed swings known at this time.
            #
            # It retains pending MSS candidates and does not need to rescan
            # old MSS setups from scratch.
            self._emit_mss(
                symbol=symbol,
                tf=tf,
                as_of=as_of,
                current_bar=current_bar,
                compressed_swings=result.compressed,
            )

            # ── Consolidation: Layer 1 ─────────────────────────
            #
            # Layer1 owns persistent ConsolidationTrackers. It receives:
            #
            #   - the one current closed candle;
            #   - ordered SwingPair objects known at this time.
            #
            # Layer1 filters to consolidation timeframes internally.
            self.layer_1.step(
                symbol=symbol,
                tf=tf,
                as_of=as_of,
                bar=current_bar,
                pairs=tuple(result.pairs),
            )

            # ── Mark current candle fully processed ────────────
            #
            # This is deliberately last. If an exception occurs before this
            # point, the watermark is not advanced and the caller can retry
            # the candle after resolving the error.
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
        Advance the persistent MSS tracker for one closed candle.

        The tracker receives only information known at the current candle:

            current_bar
            compressed_swings

        It returns only events that transition on this candle, such as:

            candidate_created
            candidate_replaced
            confirmed
            expired
            invalidated

        The exact event/status names remain defined by MSSTracker.
        """
        key = (symbol, tf)

        tracker = self._mss_trackers.get(key)
        if tracker is None:
            tracker = MSSTracker(symbol=symbol, tf=tf)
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

                # Retained for payload compatibility. It can remain None/0
                # while ATR filtering is removed from MSS logic.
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
    # Payload type -> application EventKind
    # ══════════════════════════════════════════════════════════
    @staticmethod
    def _kind_for(payload) -> str | None:
        """Map a reducer payload type to its bus event kind."""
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
        Publish an analysis event.

        `as_of` is the current closed-bar analysis time supplied by Analysis.
        A future refinement may pass a stable trace ID from the incoming
        closed candle through all events generated by that candle.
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
