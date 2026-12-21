# src/analysis/layer_1.py
"""
Layer 1 — the consolidation orchestrator.

Owns one ConsolidationTracker per (symbol, tf) — for the consolidation
TFs only (15m, 4h). On each step:
    1. receives the current bar + the fractal result (pairs)
    2. calls tracker.on_bar(bar, pairs) → list[ConsolidationEvent]
    3. maps each event → ConsolidationPayload
    4. publishes on the bus

The consolidation LOGIC lives in src.logic.consolidation (pure).
This module is the orchestrator — it wires the tracker, maps events to
payloads, and publishes. No detection logic here.

FILTER:
    Only TFs in CONSOLIDATION_TFS (default: 15m, 4h) are tracked.
    Other TFs are skipped — no tracker created, no events emitted.
    The fractal/leg/MSS pipeline in layer_0 still runs for all TFs.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import TYPE_CHECKING, Any

from src.data_structures.structures import (
    Candle,
    ConsolidationEvent,
    ConsolidationRecord,
    SwingPair,
)
from src.logic.consolidation import ConsolidationTracker
from src.analysis import structures as s
from src.pipeline.settings import TF_MINUTES

if TYPE_CHECKING:
    from src.analysis.events import Event, EventBus


log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# FILTER — which TFs get consolidation tracking
# ═══════════════════════════════════════════════════════════════════

CONSOLIDATION_TFS: frozenset[str] = frozenset({"15m", "4h"})


# ═══════════════════════════════════════════════════════════════════
# Layer 1
# ═══════════════════════════════════════════════════════════════════

class Layer1:
    """Per-feed consolidation orchestrator. One tracker per allowed TF."""

    def __init__(self, bus: "EventBus"):
        self.bus = bus
        self._trackers: dict[tuple[str, str], ConsolidationTracker] = {}

    # ── main loop ────────────────────────────────────────────
    def step(
        self,
        symbol: str,
        tf: str,
        as_of: datetime,
        bar: Candle,
        pairs: tuple[SwingPair, ...],
    ) -> None:
        """
        Process one closed bar + the current swing pairs.

        Only runs for the allowed TFs (CONSOLIDATION_TFS). Other TFs are
        skipped — the tracker is not created, no events emitted.
        """
        if tf not in CONSOLIDATION_TFS:
            return

        key = (symbol, tf)
        tracker = self._trackers.get(key)
        if tracker is None:
            tracker = ConsolidationTracker(
                symbol=symbol,
                tf=tf,
                pip_size=1.0,
                max_range_pips=60.0,
                min_candles_inside=8,
                exit_hold_bars=2,
                max_candidate_bars=30,
            )
            self._trackers[key] = tracker

        events = tracker.on_bar(bar, pairs)
        for ev in events:
            payload = self._to_payload(symbol, tf, ev, as_of)
            kind = self._kind_for(ev.kind)
            if kind:
                self._publish(kind, as_of, symbol, tf, payload)

    # ── event → payload ──────────────────────────────────────
    @staticmethod
    def _to_payload(
        symbol: str, tf: str, ev: ConsolidationEvent, as_of: datetime,
    ) -> s.ConsolidationPayload:
        rec: ConsolidationRecord | None = ev.record

        payload: dict[str, Any] = dict(
            symbol=symbol,
            tf=tf,
            kind=ev.kind,
            pair_index=rec.pair_index if rec else ev.pair_index,
            pair_label=rec.pair_label if rec else ev.pair_label,
        )

        if ev.kind == "pair_checked":
            payload.update(
                range_low=ev.range_low,
                range_high=ev.range_high,
                range_pips=ev.range_pips,
                anchor_index=ev.anchor_index,
                anchor_unix=ev.anchor_unix,
                check_result=ev.check_result,
                reason=ev.reason,
            )
            return s.ConsolidationPayload(**payload)

        if rec is None:
            return s.ConsolidationPayload(**payload)

        payload.update(
            range_low=rec.range_low,
            range_high=rec.range_high,
            range_pips=rec.range_pips,
            anchor_index=rec.anchor_index,
            anchor_unix=rec.anchor_unix,
            state=rec.state,
            start_index=rec.start_index,
            start_unix=rec.start_unix,
            candles_inside=rec.candles_inside,
            wick_out_count=rec.wick_out_count,
            equilibrium_touches=rec.equilibrium_touches,
            candles_outside_run=rec.candles_outside_run,
            outside_run_side=rec.outside_run_side,
            bars_since_start=rec.bars_since_start,
            last_price=rec.last_price,
            position=rec.position,
            zone=rec.zone,
            exit_index=rec.exit_index,
            exit_unix=rec.exit_unix,
            exit_price=rec.exit_price,
            exit_direction=rec.exit_direction,
            fail_reason=rec.fail_reason,
        )
        return s.ConsolidationPayload(**payload)

    # ── event kind → EventKind value ────────────────────────
    @staticmethod
    def _kind_for(event_kind: str) -> str | None:
        return {
            "pair_checked": s.EventKind.CONSOLIDATION_PAIR_CHECKED.value,
            "started":      s.EventKind.CONSOLIDATION_STARTED.value,
            "formed":       s.EventKind.CONSOLIDATION_FORMED.value,
            "failed":       s.EventKind.CONSOLIDATION_FAILED.value,
            "exited":       s.EventKind.CONSOLIDATION_EXITED.value,
        }.get(event_kind)

    # ── plumbing ─────────────────────────────────────────────
    def _publish(self, kind: str, as_of: datetime,
                 symbol: str, tf: str,
                 payload: s.ConsolidationPayload) -> None:
        from src.analysis.events import Event
        self.bus.publish(Event(
            kind=kind, symbol=symbol, tf=tf,
            unix=int(as_of.timestamp()),
            payload=payload, trace_id="",
        ))


__all__ = ["Layer1", "CONSOLIDATION_TFS"]