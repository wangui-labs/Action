# src/analysis/layer_0.py
"""
Layer 0 — the shot caller.

The ONLY stateful, impure module in the pipeline.
Owns per-(symbol, tf) FractalState, LegState, and MSS dedupe state.
On each step:
    1. receives snap: {tf: [closed bars ≤ as_of]} for the dirty TFs only
    2. runs analyze_full per TF
    3. step_fractals → tier 1/2 payloads
    4. step_legs     → tier 3 payloads
    5. measure_mss   → MSSDetected payloads (deduped)
    6. publishes each payload as an Event on the bus

No detection logic. No leg logic. No window reads. Just orchestration + I/O.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import TYPE_CHECKING

from src.data_structures.structures import Candle
from src.logic.fractals import analyze_full, step_fractals, FractalState
from src.logic.legs import LegState, step_legs
from src.logic.mss import measure as measure_mss
from src.analysis import structures as s
from src.pipeline.settings import TF_MINUTES

if TYPE_CHECKING:
    from src.analysis.events import Event, EventBus


log = logging.getLogger(__name__)


class Layer0:
    """Per-feed orchestrator. Holds reducer state, publishes events."""

    def __init__(self, bus: "EventBus"):
        self.bus = bus
        self._f_states: dict[tuple[str, str], FractalState] = {}
        self._l_states: dict[tuple[str, str], LegState]     = {}
        # Dedupe set for MSS: (direction, trigger_index, confirmed)
        # measure() re-returns every pattern in the window on each call —
        # this set ensures each (pattern, stage) fires exactly once.
        self._mss_seen: dict[tuple[str, str], set] = {}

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

    # ── MSS emission with dedupe ────────────────────────────
    def _emit_mss(self, symbol: str, tf: str, as_of: datetime,
                  bars: tuple[Candle, ...], result) -> None:
        """
        Run measure_mss and publish new MSSDetected events.

        measure_mss re-returns every pattern in the window on each call —
        we dedupe by (direction, trigger_index, confirmed) so each
        (pattern, stage) fires once:

            candidate  — the LL/HH formed, waiting for break
            confirmed  — a bar closed past the break level

        A candidate and its confirmed counterpart share the same
        (direction, trigger_index) but differ by the `confirmed` flag —
        both are new events, both should fire once.
        """
        mss_result = measure_mss(bars, result, verbose=False)
        if not mss_result or not mss_result.events:
            return

        key = (symbol, tf)
        seen = self._mss_seen.setdefault(key, set())

        for ev in mss_result.events:
            sig = (ev.direction, ev.trigger_index, ev.confirmed)
            if sig in seen:
                continue
            seen.add(sig)

            payload = s.MSSDetectedPayload(
                symbol=symbol, tf=tf, direction=ev.direction,
                structure_level=ev.structure_level,          # ← ADD
                reference_price=ev.reference_price,
                reference_index=ev.reference_index,
                reference_unix=ev.reference_unix,
                trigger_price=ev.trigger_price,
                trigger_index=ev.trigger_index,
                trigger_unix=ev.trigger_unix,
                break_level_price=ev.break_level_price,
                break_level_index=ev.break_level_index,
                break_level_unix=ev.break_level_unix,
                detected_unix=ev.detected_unix,
                detected_index=ev.detected_index,
                confirmed=ev.confirmed,
                break_price=ev.break_price,
                break_index=ev.break_index,
                break_unix=ev.break_unix,
                break_distance_atr=ev.break_distance_atr,
                atr_at_break=ev.atr_at_break,
                body_atr=ev.body_atr,                        # ← ADD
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