# src/analysis/layer_0.py
"""
Layer 0 — the shot caller.

The ONLY stateful, impure module in the pipeline.
Owns per-(symbol, tf) FractalState, LegState, and MSSTracker instances,
plus a Layer1 (consolidation) orchestrator that shares the same bus.
On each step:
    1. receives snap: {tf: [closed bars ≤ as_of]} for the dirty TFs only
    2. runs analyze_full per TF
    3. step_fractals → tier 1/2 payloads
    4. step_legs     → tier 3 payloads
    5. mss_tracker.on_bar → MSS payloads (stateful, per-bar)
    6. layer_1.step → consolidation payloads (filtered to 15m, 4h inside Layer1)
    7. publishes each payload as an Event on the bus

No detection logic. No leg logic. No window reads. Just orchestration + I/O.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import TYPE_CHECKING

from src.data_structures.structures import Candle
from src.logic.fractals import analyze_full, step_fractals, FractalState
from src.logic.legs import LegState, step_legs
from src.logic.mss import MSSTracker
from src.analysis import structures as s
from src.analysis.layer_1 import Layer1
from src.pipeline.settings import TF_MINUTES

if TYPE_CHECKING:
    from src.analysis.events import Event, EventBus


log = logging.getLogger(__name__)


class Layer0:
    """Per-feed orchestrator. Holds reducer state + MSS trackers + Layer 1."""

    def __init__(self, bus: "EventBus"):
        self.bus = bus
        self._f_states: dict[tuple[str, str], FractalState] = {}
        self._l_states: dict[tuple[str, str], LegState]     = {}
        # One MSSTracker per (symbol, tf). Stateful across bars —
        # holds pending candidates + seen swings. Constructed lazily
        # on first use.
        self._mss_trackers: dict[tuple[str, str], MSSTracker] = {}
        # Layer 1 — consolidation orchestrator. Shares the same bus,
        # so consolidation events interleave with fractal/leg/MSS events.
        self.layer_1 = Layer1(bus)

    # ── main loop ────────────────────────────────────────────
    def step(self, symbol: str, as_of: datetime,
             snap: dict[str, tuple[Candle, ...]]) -> None:
        """
        One pass at `as_of`, over ONLY the dirty TFs in `snap`.

        snap = {tf: [closed bars ≤ as_of]} produced by
        DataLayer.snapshot(symbol, as_of=as_of, tfs=dirty).
        TFs not in snap are not evaluated — no stale re-scan.
        """
        for tf, bars in snap.items():
            if len(bars) < 3:
                continue

            result = analyze_full(bars, verbose=False)
            key = (symbol, tf)

            # ── fractals (tier 1 + 2) ───────────────────────
            f_state = self._f_states.get(key, FractalState())
            f_state, f_payloads = step_fractals(f_state, result)
            self._f_states[key] = f_state
            for p in f_payloads:
                kind = self._kind_for(p)
                if kind:
                    self._publish(kind, as_of, symbol, tf, p)

            # ── legs (tier 3) ───────────────────────────────
            l_state = self._l_states.get(key, LegState())
            bar_seconds = TF_MINUTES[tf] * 60
            l_state, l_payloads = step_legs(
                l_state, list(result.compressed),
                bars[-1].close, bars[-1].unix_time,
                symbol=symbol, tf=tf, bar_seconds=bar_seconds,
            )
            self._l_states[key] = l_state
            for p in l_payloads:
                kind = self._kind_for(p)
                if kind:
                    self._publish(kind, as_of, symbol, tf, p)

            # ── MSS (tier 4) ────────────────────────────────
            self._emit_mss(symbol, tf, as_of, bars, result)

            # ── consolidation (layer 1) ─────────────────────
            # SwingPair objects — the tracker reads .anchor_index,
            # .range_low, .range_high, etc. on each pair. Layer 1
            # filters to its allowed TFs (15m, 4h) internally.
            self.layer_1.step(
                symbol=symbol,
                tf=tf,
                as_of=as_of,
                bar=bars[-1],
                pairs=tuple(result.pairs),
            )

    # ── MSS emission (stateful tracker per bar) ─────────────
    def _emit_mss(self, symbol: str, tf: str, as_of: datetime,
                  bars: tuple[Candle, ...], result) -> None:
        """
        Feed the current bar + compressed swings to the MSS tracker.

        The tracker is stateful — held per (symbol, tf). It returns ONLY
        the events for THIS bar (0–4 typically). No rescan, no dedupe
        needed — the tracker's own state (pending candidates + seen
        swings) is the dedupe.

        The tracker sees the compressed swing list (strictly alternating).
        """
        key = (symbol, tf)
        tracker = self._mss_trackers.get(key)
        if tracker is None:
            tracker = MSSTracker(symbol=symbol, tf=tf)
            self._mss_trackers[key] = tracker

        mss_events = tracker.on_bar(bar=bars[-1], swings=result.compressed)

        for ev in mss_events:
            payload = s.MSSDetectedPayload(
                symbol=symbol,
                tf=tf,
                direction=ev.direction,
                structure_level=ev.structure_level,
                status=ev.status,
                reference_price=ev.reference_price,
                reference_index=ev.reference_index,
                reference_unix=ev.reference_unix,
                trigger_price=ev.trigger_price,
                trigger_index=ev.trigger_index,
                trigger_unix=ev.trigger_unix,
                target_price=ev.target_price,
                target_index=ev.target_index,
                target_unix=ev.target_unix,
                created_unix=ev.created_unix,
                detected_unix=ev.detected_unix,
                detected_index=ev.detected_index,
                confirm_price=ev.confirm_price,
                confirm_index=ev.confirm_index,
                confirm_unix=ev.confirm_unix,
                atr_at_break=ev.atr_at_break,
                invalidated_reason=ev.invalidated_reason,
            )
            self._publish(s.EventKind.MSS_DETECTED.value, as_of, symbol, tf, payload)

    # ── payload → event kind ────────────────────────────────
    @staticmethod
    def _kind_for(payload) -> str | None:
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

    # ── plumbing ─────────────────────────────────────────────
    def _publish(self, kind: str, as_of: datetime,
                 symbol: str, tf: str, payload) -> None:
        from src.analysis.events import Event
        self.bus.publish(Event(
            kind=kind, symbol=symbol, tf=tf,
            unix=int(as_of.timestamp()),
            payload=payload, trace_id="",
        ))

