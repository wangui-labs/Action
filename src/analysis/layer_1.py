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










notes
Yes. **Layer 1 is already in the right shape**, but I would make a few small improvements so it stays correct, easier to debug, and easier to configure.

## Most important improvement: pass the actual bar time into the event

Right now Layer 1 publishes with:

```python
unix=int(as_of.timestamp())
```

But the consolidation event already has its own exact event time:

```python
ev.at_unix
```

For replay and time-safe analysis, use the time from the tracker event:

```python
unix=ev.at_unix
```

That ensures the published bus event says exactly when the consolidation event occurred.

Change `_publish()` to accept `event_unix`:

```python
def _publish(
    self,
    kind: str,
    event_unix: int,
    symbol: str,
    tf: str,
    payload: s.ConsolidationPayload,
) -> None:
    from src.analysis.events import Event

    self.bus.publish(Event(
        kind=kind,
        symbol=symbol,
        tf=tf,
        unix=event_unix,
        payload=payload,
        trace_id="",
    ))
```

Then in `step()`:

```python
self._publish(
    kind=kind,
    event_unix=ev.at_unix,
    symbol=symbol,
    tf=tf,
    payload=payload,
)
```

You can then remove `as_of` from `_publish()`.

---

# Second improvement: preserve a trace ID

Layer 1 currently publishes:

```python
trace_id=""
```

That means the consolidation events cannot be tied back to the original closed-bar event that caused them.

If Layer 0 has a `trace_id`, pass it into Layer 1:

```python
def step(
    self,
    symbol: str,
    tf: str,
    as_of: datetime,
    bar: Candle,
    pairs: tuple[SwingPair, ...],
    *,
    trace_id: str = "",
) -> None:
```

Then publish:

```python
trace_id=trace_id
```

This is optional if your system does not use trace IDs yet, but it is useful for debugging:

```text
BarClosed
  → fractal event
  → consolidation pair checked
  → consolidation formed
```

All can share one trace ID.

---

# Third improvement: make consolidation configuration explicit

You currently hard-code this in Layer 1:

```python
tracker = ConsolidationTracker(
    symbol=symbol,
    tf=tf,
    pip_size=1.0,
    max_range_pips=60.0,
    min_candles_inside=8,
    exit_hold_bars=2,
    max_candidate_bars=30,
)
```

That works, but it becomes difficult to tune later.

Create a configuration object or at least module constants:

```python
CONSOLIDATION_PIP_SIZE = 1.0
CONSOLIDATION_MAX_RANGE_PIPS = 60.0
CONSOLIDATION_MIN_CANDLES_INSIDE = 8
CONSOLIDATION_EXIT_HOLD_BARS = 2
CONSOLIDATION_MAX_CANDIDATE_BARS = 30
```

Then:

```python
tracker = ConsolidationTracker(
    symbol=symbol,
    tf=tf,
    pip_size=CONSOLIDATION_PIP_SIZE,
    max_range_pips=CONSOLIDATION_MAX_RANGE_PIPS,
    min_candles_inside=CONSOLIDATION_MIN_CANDLES_INSIDE,
    exit_hold_bars=CONSOLIDATION_EXIT_HOLD_BARS,
    max_candidate_bars=CONSOLIDATION_MAX_CANDIDATE_BARS,
)
```

Later you can make configuration per timeframe:

```python
CONSOLIDATION_CONFIG_BY_TF = {
    "15m": {
        "max_range_pips": 60.0,
        "min_candles_inside": 8,
        "max_candidate_bars": 30,
    },
    "4h": {
        "max_range_pips": 120.0,
        "min_candles_inside": 8,
        "max_candidate_bars": 42,
    },
}
```

---

# Fourth improvement: fix the `min_candles_inside` type in consolidation

This is technically in `consolidation.py`, but it affects Layer 1.

Current:

```python
min_candles_inside: float = DEFAULT_MIN_CANDLES_INSIDE
```

Change to:

```python
min_candles_inside: int = DEFAULT_MIN_CANDLES_INSIDE
```

Layer 1 already passes an integer:

```python
min_candles_inside=8
```

So no Layer 1 calling code needs to change.

---

# Fifth improvement: add tracker visibility for debugging

Layer 1 owns the tracker dictionary, but nothing outside Layer 1 can inspect current ranges.

Add:

```python
def tracker_for(
    self,
    symbol: str,
    tf: str,
) -> ConsolidationTracker | None:
    """Return the current tracker for debugging or read-only status."""
    return self._trackers.get((symbol, tf))
```

Or a safer summary method:

```python
def active_range(
    self,
    symbol: str,
    tf: str,
) -> ConsolidationRecord | None:
    tracker = self._trackers.get((symbol, tf))
    return tracker.active_range if tracker else None
```

Then a later analysis/status layer can ask:

```python
active = layer_1.active_range("XAUUSDm", "15m")

if active and active.is_confirmed:
    print(active.describe())
```

This does not change state; it only helps you inspect it.

---

# Sixth improvement: ensure the bar and pair data match the timeframe

Layer 1 receives:

```python
symbol
tf
bar
pairs
```

Add optional debug validation before tracker processing:

```python
if bar.symbol != symbol or bar.timeframe != tf:
    log.warning(
        "Consolidation input mismatch: step=%s/%s bar=%s/%s",
        symbol,
        tf,
        bar.symbol,
        bar.timeframe,
    )
    return
```

You can also validate pairs in debug mode:

```python
for pair in pairs:
    if pair.symbol != symbol or pair.timeframe != tf:
        log.warning(
            "Skipping mismatched SwingPair for %s %s",
            symbol,
            tf,
        )
        return
```

This catches accidental cross-timeframe errors early.

---

# Seventh improvement: add useful Layer 1 log lines

The tracker already emits events, but a small Layer 1 debug log helps diagnose pipeline flow:

```python
if events:
    log.debug(
        "consolidation step sym=%s tf=%s bar_idx=%d unix=%d events=%s",
        symbol,
        tf,
        bar.index,
        bar.unix_time,
        [event.kind for event in events],
    )
```

Use this only at debug level. Do not log every normal bar at info level.

---

# Suggested improved `step()` shape

```python
def step(
    self,
    symbol: str,
    tf: str,
    as_of: datetime,
    bar: Candle,
    pairs: tuple[SwingPair, ...],
    *,
    trace_id: str = "",
) -> None:
    if tf not in CONSOLIDATION_TFS:
        return

    if bar.symbol != symbol or bar.timeframe != tf:
        log.warning(
            "Consolidation input mismatch: step=%s/%s bar=%s/%s",
            symbol,
            tf,
            bar.symbol,
            bar.timeframe,
        )
        return

    tracker = self._trackers.get((symbol, tf))
    if tracker is None:
        tracker = self._make_tracker(symbol, tf)
        self._trackers[(symbol, tf)] = tracker

    events = tracker.on_bar(bar, pairs)

    if events:
        log.debug(
            "consolidation sym=%s tf=%s bar_idx=%d events=%s",
            symbol,
            tf,
            bar.index,
            [event.kind for event in events],
        )

    for event in events:
        kind = self._kind_for(event.kind)
        if kind is None:
            continue

        payload = self._to_payload(symbol, tf, event, as_of)

        self._publish(
            kind=kind,
            event_unix=event.at_unix,
            symbol=symbol,
            tf=tf,
            payload=payload,
            trace_id=trace_id,
        )
```

---

# One point to decide: counting the first post-anchor candle

Layer 1 itself does not need a change for this. It always sends the current bar correctly:

```python
tracker.on_bar(bar, pairs)
```

The change belongs inside `ConsolidationTracker`.

As noted earlier, your tracker currently:

```text
Anchor at index 20
First bar after anchor at index 21:
    emits pair_checked and started

Index 22:
    begins counting inside candles
```

If you want index `21` to be the first countable candle, modify the tracker—not Layer 1.

---

# Recommended changes in priority order

1. **Publish with `ev.at_unix`, not only `as_of.timestamp()`.**
2. **Pass trace IDs through Layer 1, if Layer 0 has them.**
3. **Move hard-coded tracker settings into named configuration constants.**
4. **Add read-only `active_range()` or `tracker_for()` inspection.**
5. **Add input/timeframe validation and debug logging.**
6. Correct `min_candles_inside` to `int` in the logic file.
7. Decide whether the first post-anchor candle should count; update the tracker if yes.

None of these changes require changing the overall pipeline design.
