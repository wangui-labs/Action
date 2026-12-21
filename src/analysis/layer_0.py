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

## Bottom line

After those Layer 1 improvements, you should mainly see **cleaner, more trustworthy consolidation events and easier debugging**—not a different consolidation strategy.

Your pipeline is already correctly dependent on Layer 0. Layer 0 is the orchestrator: it runs fractals, legs, MSS, then calls Layer 1. This line is correct:

```python
self.layer_1 = Layer1(bus)
```

It gives Layer 0 one persistent Layer 1 instance, and Layer 1 then owns persistent consolidation trackers for each symbol/timeframe.

---

# What you are likely to see after the Layer 1 improvements

## 1. Correct event timestamps

Before the change, Layer 1 publishes with:

```python
unix=int(as_of.timestamp())
```

After the change, it should publish with:

```python
unix=ev.at_unix
```

Usually these will be the same. But using `ev.at_unix` is more accurate because that is the exact candle timestamp the consolidation tracker used.

Example:

```text
15m candle closes at Unix 1735689600.
The tracker emits CONSOLIDATION_FORMED.

Published event Unix:
before: as_of timestamp
after:  ev.at_unix, the tracker event timestamp
```

This makes replay logs and event ordering more reliable.

---

## 2. Better traceability between analysis events

Once you pass a `trace_id`, all events caused by the same closed bar can share it.

Example:

```text
BarClosed: idx=200, unix=...
trace_id=abc-123

SwingHighConfirmed
trace_id=abc-123

CompressedSwingFormed
trace_id=abc-123

MSS candidate_created
trace_id=abc-123

Consolidation pair_checked
trace_id=abc-123
```

Then when reviewing logs, you can see exactly which closed bar caused each event.

Currently Layer 0 publishes all events with:

```python
trace_id=""
```

So first you need a real trace ID created higher in the pipeline—likely when the new closed candle/event enters analysis. Layer 1 can preserve it once it exists.

---

## 3. Easier tuning of consolidation rules

If you move this:

```python
pip_size=1.0,
max_range_pips=60.0,
min_candles_inside=8,
exit_hold_bars=2,
max_candidate_bars=30,
```

into named config values, you will not see a behavior change right away.

What you gain is safer later tuning.

Instead of hunting inside `Layer1.step()`, you can change:

```python
CONSOLIDATION_MAX_RANGE_PIPS = 60.0
```

to:

```python
CONSOLIDATION_MAX_RANGE_PIPS = 80.0
```

Or tune 15m and 4h separately.

Example future configuration:

```python
CONSOLIDATION_CONFIG_BY_TF = {
    "15m": {
        "max_range_pips": 60.0,
        "min_candles_inside": 8,
        "exit_hold_bars": 2,
        "max_candidate_bars": 30,
    },
    "4h": {
        "max_range_pips": 120.0,
        "min_candles_inside": 8,
        "exit_hold_bars": 2,
        "max_candidate_bars": 42,
    },
}
```

That matters because `30` bars means very different elapsed time:

```text
15m: 30 bars = 7.5 hours
4h:  30 bars = 5 days
```

---

## 4. Easier answer to “are we currently consolidating?”

If you add Layer 1 read-only access:

```python
active = layer_1.active_range("XAUUSDm", "15m")
```

you can inspect the tracker’s state without changing it.

Examples:

```python
if active is None:
    print("No active consolidation candidate.")

elif active.is_confirmed:
    print(
        f"Confirmed box: "
        f"{active.range_low} to {active.range_high}"
    )

else:
    print(
        f"Testing range: "
        f"{active.range_low} to {active.range_high}, "
        f"inside={active.candles_inside}/8"
    )
```

This is useful to a later decision layer or dashboard/logging layer.

---

## 5. Earlier detection of pipeline mistakes

Adding validation means Layer 1 can catch a mistake like this:

```text
Layer 0 says:
symbol = XAUUSDm
tf = 15m

But bar says:
symbol = EURUSD
timeframe = 1h
```

Instead of processing incorrect data, Layer 1 logs a warning and skips it.

You ideally never see these warnings. If you do, they reveal a real data-routing problem.

---

# How Layer 0 and Layer 1 work together

Your understanding is right:

> Layer 1 depends on Layer 0 to provide the current candle and the current swing pairs.

The relationship is:

```text
Analysis
  ↓
Layer 0
  ├── fractals
  ├── legs
  ├── MSS
  └── Layer 1 consolidation
```

In code:

```python
self.layer_1 = Layer1(bus)
```

means:

```text
When Layer 0 is created, it creates one Layer 1 instance.
Both use the same EventBus.
```

Then for each dirty timeframe at each time `t`, Layer 0 calls:

```python
self.layer_1.step(
    symbol=symbol,
    tf=tf,
    as_of=as_of,
    bar=bars[-1],
    pairs=tuple(result.pairs),
)
```

This is exactly the right place to call Layer 1.

---

# Why `self.layer_1 = Layer1(bus)` matters

Layer 1 must remain alive between candles.

If Layer 0 created a new Layer 1 every time it processed a candle, like this:

```python
Layer1(self.bus).step(...)
```

then every new bar would create a new consolidation tracker with:

```text
state = IDLE
cursor = 0
active range = None
```

It would forget everything:

```text
inside candle count
active range
outside-close run
equilibrium touches
previous pair cursor
```

Your current code avoids that problem:

```python
self.layer_1 = Layer1(bus)
```

Layer 1 persists, and it keeps its tracker dictionary:

```python
self._trackers[(symbol, tf)]
```

So the tracker remembers where it is between bar arrivals.

---

# Current Layer 0 order is sensible

At every timeframe/bar, you currently do:

```text
1. analyze_full(bars)
2. update fractal state and emit fractal events
3. update leg state and emit leg events
4. update MSS tracker
5. update consolidation tracker
```

That is a logical order.

```text
Fractals first:
    produce the current swing/structure information.

Legs second:
    use compressed swings.

MSS third:
    uses current compressed swings.

Consolidation fourth:
    uses current swing pairs.
```

Both MSS and consolidation are downstream consumers of the fractal output.

---

# Small integration improvement in Layer 0

Layer 0 currently sends:

```python
as_of=as_of
```

to Layer 1, while the actual candle is:

```python
bar=bars[-1]
```

For clarity and time safety, the expected relationship should always be:

```python
bar.unix_time == int(as_of.timestamp())
```

During a multi-timeframe replay, this may not always be true depending on how `as_of` is chosen. The `as_of` time represents the global analysis time, while `bars[-1]` represents the latest closed bar for a particular timeframe.

Example:

```text
Global time: 10:15
15m latest closed bar: 10:15
4h latest closed bar: 08:00
```

That is why using `ev.at_unix` from the tracker is better than publishing the global `as_of` timestamp.

---

# Recommended small Layer 0 update for trace IDs

When calling Layer 1, later add:

```python
self.layer_1.step(
    symbol=symbol,
    tf=tf,
    as_of=as_of,
    bar=bars[-1],
    pairs=tuple(result.pairs),
    trace_id="",
)
```

Then modify Layer 1 to preserve it.

For now, leaving `trace_id=""` is functionally okay. It only limits auditability.

---

# One important performance note

Your consolidation pipeline is stateful and efficient **after the `analyze_full(bars)` call**.

However, Layer 0 still does this per dirty timeframe:

```python
result = analyze_full(bars, verbose=False)
```

During historical catch-up, `bars` is a growing slice:

```text
3 bars
4 bars
5 bars
...
full history
```

So fractal computation may still be a major catch-up cost.

Consolidation itself is not repeatedly scanning all historical candles. It receives:

```python
one current bar
one current pair list
```

and maintains state. That is good.

But the production of:

```python
result.compressed
result.pairs
```

still recalculates full fractal analysis on the current window every step.

So, in simple terms:

```text
Consolidation has become incremental.
Fractal analysis may still be batch-style during catch-up.
MSS has also been changed toward incremental tracking.
```

The next performance focus after MSS is likely incremental fractal updating—not Layer 1.

---

# Expected final flow

```text
New closed candle at time t
    ↓
Data window adds candle
    ↓
Layer 0 processes only the affected timeframe
    ↓
Fractals update current nodes / compressed swings / pairs
    ↓
Leg state updates
    ↓
MSS tracker checks active MSS candidates
    ↓
Layer 1 consolidation tracker checks active range candidate
    ↓
EventBus publishes only new state transitions
    ↓
Later decision/order code may react to completed events
```

This is the correct forward-moving design for your application.


                     
