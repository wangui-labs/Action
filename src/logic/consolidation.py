# src/logic/consolidation.py
"""
Consolidation — forward-looking range tracker (pure logic).

Uses SwingPair objects from data_structures.structures. SwingPair
exposes: low_node, high_node, range_low, range_high, range_width,
anchor_node, anchor_index, anchor_unix.

RULES
─────
1. Swing pairs are checked in order: a-b → b-c → c-d → ...
2. A pair with range > max_range_pips is rejected before candle work.
3. Counting begins only after the pair's anchor.
4. Body inside = range_low ≤ min(open, close) and max(open, close) ≤ range_high.
5. Forms after min_candles_inside inside candles (default 8).
6. Wicks outside don't break the range if the body stays inside — recorded.
7. Breakout requires exit_hold_bars consecutive closes on the SAME side.
8. Only one active range at a time. Next pair on the bar after fail/exit.

EVENT KINDS
───────────
pair_checked — accepted / width_reject / invalid_range
started      — a pair became a candidate
formed       — candidate reached min_candles_inside inside candles
failed       — early_exit / stagnated
exited       — confirmed range broke out (same-side closes)
"""
from __future__ import annotations

import logging
from dataclasses import replace
from typing import Optional, Sequence

from src.data_structures.structures import (
    Candle,
    CloseEvent,
    ConsolidationEvent,
    ConsolidationRecord,
    SwingPair,
    WickEvent,
)


log = logging.getLogger(__name__)


# ── Configuration defaults ─────────────────────────────────────────
DEFAULT_MAX_RANGE_PIPS = 60.0
DEFAULT_MIN_CANDLES_INSIDE = 8
DEFAULT_EXIT_HOLD_BARS = 2
DEFAULT_MAX_CANDIDATE_BARS = 30


# ═══════════════════════════════════════════════════════════════════
# Consolidation tracker
# ═══════════════════════════════════════════════════════════════════

class ConsolidationTracker:
    """
    Forward-looking consolidation tracker for one symbol/timeframe.

    Input: on_bar(closed_bar, ordered_swing_pairs)

    Behavior:
        • Checks pairs in order — one active range at a time.
        • Does not inspect later pairs while a range is active.
        • Counts candles only after pair.anchor_index / anchor_unix.
        • Begins next pair on the bar after failure/exit.
    """

    def __init__(
        self,
        *,
        symbol: str,
        tf: str,
        pip_size: float = 1.0,
        max_range_pips: float = DEFAULT_MAX_RANGE_PIPS,
        min_candles_inside: int = DEFAULT_MIN_CANDLES_INSIDE,
        exit_hold_bars: int = DEFAULT_EXIT_HOLD_BARS,
        max_candidate_bars: int = DEFAULT_MAX_CANDIDATE_BARS,
    ):
        if pip_size <= 0:
            raise ValueError("pip_size must be greater than zero")
        if max_range_pips <= 0:
            raise ValueError("max_range_pips must be greater than zero")
        if min_candles_inside <= 0:
            raise ValueError("min_candles_inside must be greater than zero")
        if exit_hold_bars <= 0:
            raise ValueError("exit_hold_bars must be greater than zero")
        if max_candidate_bars <= 0:
            raise ValueError("max_candidate_bars must be greater than zero")

        self.symbol = symbol
        self.tf = tf
        self.pip_size = pip_size
        self.max_range_pips = max_range_pips
        self.min_candles_inside = min_candles_inside
        self.exit_hold_bars = exit_hold_bars
        self.max_candidate_bars = max_candidate_bars

        self._state: str = "IDLE"
        self._active: Optional[ConsolidationRecord] = None
        self._cursor: int = 0

    # ── Read-only state ─────────────────────────────────────────
    @property
    def active_range(self) -> Optional[ConsolidationRecord]:
        return self._active

    @property
    def is_ranging(self) -> bool:
        return self._state == "CONFIRMED" and self._active is not None

    @property
    def state(self) -> str:
        return self._state

    @property
    def cursor(self) -> int:
        return self._cursor

    # ══════════════════════════════════════════════════════════
    # Public: one closed candle in, events out
    # ══════════════════════════════════════════════════════════
    def on_bar(
        self,
        bar: Candle,
        pairs: Sequence[SwingPair],
    ) -> list[ConsolidationEvent]:
        """Process one closed candle. Returns the events for this bar."""
        if self._state == "IDLE":
            return self._try_start_next_pair(bar, pairs)

        if self._state == "CANDIDATE":
            event = self._advance_candidate(bar)
            return [event] if event is not None else []

        if self._state == "CONFIRMED":
            event = self._advance_confirmed(bar)
            return [event] if event is not None else []

        log.warning(
            "Unknown consolidation state for %s %s: %s",
            self.symbol, self.tf, self._state,
        )
        return []

    # ══════════════════════════════════════════════════════════
    # IDLE: check pairs in order
    # ══════════════════════════════════════════════════════════
    def _try_start_next_pair(
        self,
        bar: Candle,
        pairs: Sequence[SwingPair],
    ) -> list[ConsolidationEvent]:
        events: list[ConsolidationEvent] = []
        pairs_list = list(pairs)

        while self._cursor < len(pairs_list):
            pair_index = self._cursor
            pair = pairs_list[pair_index]

            anchor_index = pair.anchor_index
            anchor_unix = pair.anchor_unix

            # Wait until the bar after the anchor — don't advance the cursor
            if bar.index <= anchor_index or bar.unix_time <= anchor_unix:
                break

            range_low = pair.range_low
            range_high = pair.range_high
            range_price = pair.range_width
            range_pips = range_price / self.pip_size
            pair_label = _pair_label(pair_index)

            if range_price <= 0:
                events.append(self._pair_checked_event(
                    bar=bar, pair_index=pair_index, pair_label=pair_label,
                    range_low=range_low, range_high=range_high,
                    range_pips=range_pips,
                    anchor_index=anchor_index, anchor_unix=anchor_unix,
                    check_result="invalid_range",
                    reason="range_high_not_above_range_low",
                ))
                self._cursor += 1
                continue

            if range_pips > self.max_range_pips:
                events.append(self._pair_checked_event(
                    bar=bar, pair_index=pair_index, pair_label=pair_label,
                    range_low=range_low, range_high=range_high,
                    range_pips=range_pips,
                    anchor_index=anchor_index, anchor_unix=anchor_unix,
                    check_result="width_reject",
                    reason="range_exceeds_maximum",
                ))
                self._cursor += 1
                continue

            events.append(self._pair_checked_event(
                bar=bar, pair_index=pair_index, pair_label=pair_label,
                range_low=range_low, range_high=range_high,
                range_pips=range_pips,
                anchor_index=anchor_index, anchor_unix=anchor_unix,
                check_result="accepted", reason=None,
            ))
            events.append(self._start_candidate(
                pair=pair, pair_index=pair_index,
                pair_label=pair_label, bar=bar,
            ))
            break

        return events

    def _pair_checked_event(
        self, *, bar: Candle, pair_index: int, pair_label: str,
        range_low: float, range_high: float, range_pips: float,
        anchor_index: int, anchor_unix: int,
        check_result: str, reason: Optional[str],
    ) -> ConsolidationEvent:
        return ConsolidationEvent(
            kind="pair_checked",
            at_index=bar.index, at_unix=bar.unix_time,
            pair_index=pair_index, pair_label=pair_label,
            range_low=round(range_low, 5),
            range_high=round(range_high, 5),
            range_pips=round(range_pips, 2),
            anchor_index=anchor_index, anchor_unix=anchor_unix,
            check_result=check_result, reason=reason,
        )

    def _start_candidate(
        self, *, pair: SwingPair, pair_index: int,
        pair_label: str, bar: Candle,
    ) -> ConsolidationEvent:
        range_low = pair.range_low
        range_high = pair.range_high
        range_pips = pair.range_width / self.pip_size
        position, zone = _zone(bar.close, range_low, range_high)

        record = ConsolidationRecord(
            symbol=self.symbol, tf=self.tf,
            pair_index=pair_index, pair_label=pair_label,
            range_low=round(range_low, 5),
            range_high=round(range_high, 5),
            range_pips=round(range_pips, 2),
            low_swing_index=pair.low_node.index,
            low_swing_unix=pair.low_node.unix_time,
            low_swing_price=round(pair.low_node.price, 5),
            high_swing_index=pair.high_node.index,
            high_swing_unix=pair.high_node.unix_time,
            high_swing_price=round(pair.high_node.price, 5),
            anchor_index=pair.anchor_index,
            anchor_unix=pair.anchor_unix,
            start_index=bar.index, start_unix=bar.unix_time,
            state="candidate",
            last_price=round(bar.close, 5),
            position=round(position, 3), zone=zone,
        )

        self._active = record
        self._state = "CANDIDATE"

        return ConsolidationEvent(
            kind="started", record=record,
            at_index=bar.index, at_unix=bar.unix_time,
        )

    # ══════════════════════════════════════════════════════════
    # CANDIDATE: wait for formation or failure
    # ══════════════════════════════════════════════════════════
    def _advance_candidate(self, bar: Candle) -> Optional[ConsolidationEvent]:
        record = self._active
        assert record is not None

        if not _is_after_anchor(bar, record):
            return None

        updated = self._update_record_for_bar(record, bar)

        if updated.candles_outside_run >= self.exit_hold_bars:
            failed = replace(
                updated, state="failed", fail_reason="early_exit",
                exit_index=bar.index, exit_unix=bar.unix_time,
                exit_price=round(bar.close, 5),
                exit_direction=_exit_direction(updated.outside_run_side),
            )
            self._finish_active_pair()
            return ConsolidationEvent(
                kind="failed", record=failed,
                at_index=bar.index, at_unix=bar.unix_time,
            )

        if updated.candles_inside >= self.min_candles_inside:
            formed = replace(updated, state="confirmed")
            self._active = formed
            self._state = "CONFIRMED"
            return ConsolidationEvent(
                kind="formed", record=formed,
                at_index=bar.index, at_unix=bar.unix_time,
            )

        if updated.bars_since_start >= self.max_candidate_bars:
            failed = replace(
                updated, state="failed", fail_reason="stagnated",
                exit_index=bar.index, exit_unix=bar.unix_time,
                exit_price=round(bar.close, 5),
            )
            self._finish_active_pair()
            return ConsolidationEvent(
                kind="failed", record=failed,
                at_index=bar.index, at_unix=bar.unix_time,
            )

        self._active = updated
        return None

    # ══════════════════════════════════════════════════════════
    # CONFIRMED: wait for exit
    # ══════════════════════════════════════════════════════════
    def _advance_confirmed(self, bar: Candle) -> Optional[ConsolidationEvent]:
        record = self._active
        assert record is not None

        if not _is_after_anchor(bar, record):
            return None

        updated = self._update_record_for_bar(record, bar)

        if updated.candles_outside_run >= self.exit_hold_bars:
            exited = replace(
                updated, state="exited",
                exit_index=bar.index, exit_unix=bar.unix_time,
                exit_price=round(bar.close, 5),
                exit_direction=_exit_direction(updated.outside_run_side),
            )
            self._finish_active_pair()
            return ConsolidationEvent(
                kind="exited", record=exited,
                at_index=bar.index, at_unix=bar.unix_time,
            )

        self._active = updated
        return None

    # ══════════════════════════════════════════════════════════
    # Shared candle processing
    # ══════════════════════════════════════════════════════════
    def _update_record_for_bar(
        self, record: ConsolidationRecord, bar: Candle,
    ) -> ConsolidationRecord:
        body_low = min(bar.open, bar.close)
        body_high = max(bar.open, bar.close)

        body_inside = (
            record.range_low <= body_low
            and body_high <= record.range_high
        )
        close_inside = record.range_low <= bar.close <= record.range_high

        wick_above = bar.high > record.range_high
        wick_below = bar.low < record.range_low
        wick_out = body_inside and (wick_above or wick_below)

        position, zone = _zone(bar.close, record.range_low, record.range_high)

        if close_inside:
            close_side: Optional[str] = None
            outside_run = 0
            outside_run_side = None
        else:
            close_side = "above" if bar.close > record.range_high else "below"
            if record.outside_run_side == close_side:
                outside_run = record.candles_outside_run + 1
            else:
                outside_run = 1
            outside_run_side = close_side

        wick_events = record.wick_events
        if wick_out:
            wick_side = ("both" if wick_above and wick_below
                         else "above" if wick_above else "below")
            overshoot_above = max(0.0, bar.high - record.range_high) / self.pip_size
            overshoot_below = max(0.0, record.range_low - bar.low) / self.pip_size
            wick_events = record.wick_events + (
                WickEvent(
                    index=bar.index, unix=bar.unix_time,
                    side=wick_side,
                    bar_high=round(bar.high, 5), bar_low=round(bar.low, 5),
                    overshoot_above=round(overshoot_above, 2),
                    overshoot_below=round(overshoot_below, 2),
                ),
            )

        close_events = record.close_events
        if close_side is not None:
            overshoot = (
                (bar.close - record.range_high) if close_side == "above"
                else (record.range_low - bar.close)
            ) / self.pip_size
            close_events = record.close_events + (
                CloseEvent(
                    index=bar.index, unix=bar.unix_time,
                    close=round(bar.close, 5),
                    side=close_side,
                    overshoot=round(overshoot, 2),
                    run_count=outside_run,
                ),
            )

        is_equilibrium_touch = body_inside and zone == "equilibrium"

        return replace(
            record,
            candles_inside=record.candles_inside + (1 if body_inside else 0),
            wick_out_count=record.wick_out_count + (1 if wick_out else 0),
            candles_outside_run=outside_run,
            outside_run_side=outside_run_side,
            equilibrium_touches=(
                record.equilibrium_touches + 1
                if is_equilibrium_touch else record.equilibrium_touches
            ),
            bars_since_start=record.bars_since_start + 1,
            last_price=round(bar.close, 5),
            position=round(position, 3),
            zone=zone,
            wick_events=wick_events,
            close_events=close_events,
        )

    def _finish_active_pair(self) -> None:
        self._active = None
        self._state = "IDLE"
        self._cursor += 1


# ═══════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════

def _is_after_anchor(bar: Candle, record: ConsolidationRecord) -> bool:
    return (
        bar.index > record.anchor_index
        and bar.unix_time > record.anchor_unix
    )


def _pair_label(pair_index: int) -> str:
    if 0 <= pair_index < 25:
        return (f"{chr(ord('a') + pair_index)}-"
                f"{chr(ord('a') + pair_index + 1)}")
    return f"pair_{pair_index}"


def _exit_direction(outside_run_side: Optional[str]) -> Optional[str]:
    if outside_run_side == "above":
        return "up"
    if outside_run_side == "below":
        return "down"
    return None


def _zone(price: float, low: float, high: float) -> tuple[float, str]:
    span = high - low
    if span <= 0:
        return 0.5, "equilibrium"
    position = (price - low) / span
    if position < 0.4:
        return position, "discount"
    if position > 0.6:
        return position, "premium"
    return position, "equilibrium"


def make_tracker(
    symbol: str,
    tf: str,
    *,
    pip_size: float = 1.0,
    max_range_pips: float = DEFAULT_MAX_RANGE_PIPS,
) -> ConsolidationTracker:
    return ConsolidationTracker(
        symbol=symbol, tf=tf,
        pip_size=pip_size, max_range_pips=max_range_pips,
    )


__all__ = [
    "ConsolidationTracker",
    "DEFAULT_EXIT_HOLD_BARS",
    "DEFAULT_MAX_CANDIDATE_BARS",
    "DEFAULT_MAX_RANGE_PIPS",
    "DEFAULT_MIN_CANDLES_INSIDE",
    "make_tracker",
]





"""
# 📝 Consolidation Modification Notes — for tomorrow

**Date written:** 2026-12-21 (session notes)  
**Context:** Layer 1 consolidation pipeline is wired and running clean (6-month replay, 18,055 events, no errors). Below are the **open design ideas** raised at the end of the session — none implemented yet. This is the todo list.

---

## 1. 🎯 Determine the right `max_range_pips` per timeframe (15m, 4h)

### The problem
`CONSOLIDATION_MAX_RANGE_PIPS = 60.0` is a **hard cap applied identically to 15m and 4h** (in `layer_1.py`). A pair at 60.1 pips is rejected → never tracked → **we have no idea if it would have formed**. A 0.2-pip difference flips a pair from "invisible" to "tracked."

From the 4h log read-through:
- ~45 of ~70 pairs were `width_reject` (widths 60.61 → 186.66 pips)
- Only 4 of ~70 pairs actually **formed**
- 60 pips on XAUUSD (pip_size=1.0) is a tight box on gold — **likely too tight for 4h**

### The idea
**One-off regression run** — NOT a permanent feature:

1. Replay the full 6-month window through an **uncapped** `ConsolidationTracker(max_range_pips=∞)` per TF.
2. Collect the **width of every pair that reached `formed`** (and `exited` / `failed`).
3. Print the distribution per TF: **min / p25 / median / p75 / max**.
4. Print a **cap-sweep table**: *"if cap = X, how many formed ranges survive?"* — for X = 40, 50, 60, 70, 80, 90, 100, 110, 120, 150, 200.
5. Pick the **smallest cap** that keeps most would-be-formed ranges → set per-TF config.

### The script
- Location: `tools/range_regression.py` (one-off — delete after, or keep as a diagnostic)
- Standalone: imports `ConsolidationTracker` + `analyze_full` + `bootstrap`, **does NOT touch `Layer1` / `Layer0` / `printer` / `events`**
- Uses the **same** `min_candles_inside=8`, `exit_hold_bars=2`, `max_candidate_bars=30` as production — **only `max_range_pips` is changed to `inf`** — so the comparison is apples-to-apples
- Prints a per-TF report + cap sweep

### The decision output (what to look for)
```
── XAUUSDm 4h  (bars=540, pairs_checked=71) ──
  FORMED : n=11
      min=47.24  median=78.45  max=138.10

  cap sweep:
      cap= 40p → formed kept =  0 / 11
      cap= 60p → formed kept =  4 / 11   ← current setting
      cap= 80p → formed kept =  9 / 11
      cap=100p → formed kept = 11 / 11
```
→ If 80 keeps 9/11 and 100 keeps 11/11, **the right 4h cap is ~100** (or 80 if the 100+ ones look like noise — strategy judgment).

### Then — the implementation (after picking the cap)
Add per-TF config to `layer_1.py`:
```python
CONSOLIDATION_CONFIG_BY_TF = {
    "15m": {"max_range_pips": 60.0,  "max_candidate_bars": 30},
    "4h":  {"max_range_pips": 100.0, "max_candidate_bars": 42},   # ← tune from regression
}
```
and change `Layer1._make_tracker(symbol, tf)` to read from that dict based on `tf` instead of the flat `CONSOLIDATION_MAX_RANGE_PIPS` constant.

> ⚠️ Note the `max_candidate_bars` comment from `Bottom line.txt`: 30 bars = **7.5 hours on 15m** but **5 days on 4h**. Same tuning concern applies — should probably be larger on 4h. Factor into the same per-TF config.

**Status:** ⏳ **Idea — not built.** Run the script, read the sweep, then make the per-TF config change.

---

## 2. 🔗 Traceability — pair labels must identify the actual swings

### The problem
`pair : c-d (index 2)` — `c-d` is an **ordinal label** from `_pair_label(pair_index)`:
- `pair_index=0` → `a-b`, `1` → `b-c`, …, `24` → `y-z`, `25+` → `pair_25`…
- It's just "the Nth pair in the `pairs` list" — **it does NOT tell you which swings** it references.
- Two different TF windows both have a `c-d` at the same index → **ambiguous across TFs**
- You can't look at `c-d` and know "that's swing_high@262 → swing_low@263"

### The idea
**`_pair_label` should include the actual swing indices + types** from `SwingPair`:

```python
def _pair_label(pair: SwingPair, pair_index: int) -> str:
    return (f"pair#{pair_index} "
            f"({pair.start.swing_type}@{pair.start.index}"
            f"→{pair.end.swing_type}@{pair.end.index})")
```

→ `c-d (index 2)` becomes:
```
pair#2 (swing_high@262→swing_low@263)
```
- **Identifying** — names the actual swings
- Still has the ordinal (`pair#2`) for ordering
- Works across TFs — `pair#2` in 15m and `pair#2` in 4h now have different swing indices → distinguishable

### Where
`src/logic/consolidation.py` — `_pair_label()` (1 function). Called once per pair in `_try_start_next_pair` (the label is computed once at the top of the while loop, used in 3 branches — so only the **one line** that calls `_pair_label(pair_index)` needs to change to `_pair_label(pair, pair_index)`).

### Status
⏳ **Idea — not built.** Small change: 1 function + 1 call site in `consolidation.py`.

---

## 3. 🕐 Traceability — `anchor : index=263` needs human-readable context

### The problem
```
anchor : index=263  unix=1787587200
```
- `anchor_index = pair.anchor_index` = **`pair.end.index`** — the *end* swing's candle index (the most recent confirmed swing; the pair is anchored there and counting starts after it).
- **It IS the actual candle index** — the number is correct and traceable to the raw data.
- But the log shows **only index + unix** — you can't read "which candle is that in human terms?"
  - `index=263` → what date/time?
  - `unix=1787587200` → what NY time? what price?
- You need the reader to see: **"anchor = candle 263, 2026-08-22 12:00 UTC, at price X"**

### The idea
In the printer (`_format_consolidation` in `printer.py`), when printing the `anchor` line, also print:
- **human-readable datetime** (convert `anchor_unix` → `"2026-08-22 12:00 UTC"`)
- **the anchor price** (if available — the anchor is `pair.end`; the record stores `low_swing_price` / `high_swing_price`, one of which is the anchor)

Add a helper:
```python
from datetime import datetime, timezone

def _fmt_unix(unix: int | None) -> str:
    if unix is None:
        return "—"
    return datetime.fromtimestamp(unix, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
```
Change the anchor line:
```python
lines.append(
    f"  anchor            : index={_fmt_optional(p.anchor_index)}  "
    f"unix={_fmt_optional(p.anchor_unix)}  "
    f"({_fmt_unix(p.anchor_unix)})"
)
```

### Also open: "a simple dictionary for the candles that are inside the box"
The user mentioned: *"we can create a simple dictionary for the candles that are inside the box"* — i.e., store **which candle indices are inside the range** for debugging traceability.
- Would be a new field on `ConsolidationRecord`, e.g. `candles_inside_indices: tuple[int, ...]`
- Populated in `_update_record_for_bar` (append `bar.index` when `body_inside`)
- Printed by the printer when `candles_inside > 0`
- **Bigger change than #2/#3** — needs a decision on whether to persist it (memory cost for large ranges) or just print-on-demand

### Status
⏳ **Idea — not built.** Two parts: (a) anchor human-readable formatting = small; (b) inside-candles dictionary = bigger, needs a decision.

---

## 4. 🔢 Explain `position: -3.10300` (negative position)

### The problem
```
position : -3.10300    zone : discount
```
A reader sees a negative number and asks "why? is it a bug?"
It's **not a bug** — but the log doesn't explain it.

### What it actually is
`position = (close − range_low) / (range_high − range_low)` (from `_zone` in `consolidation.py`):
- `0` = at range_low
- `0.5` = equilibrium (midpoint)
- `1.0` = at range_high
- `>1` = above range_high (premium)
- `<0` = below range_low (discount)

For `k-l`: `range_low=4571.35, range_high=4618.123, last_price=4426.213` →
`position = (4426.213 − 4571.35) / 46.773 = −3.103`
→ **price is 3.1 box-widths BELOW range_low** — a deep downside break (that's why it failed `early_exit`). Correct math, `zone=discount` is also correct.

### The idea
In `printer.py` (`_format_consolidation`), when printing `position`, add a **human note** + merge with `zone`:
```python
if p.position is not None:
    if p.position < 0:
        note = f"{abs(p.position):.2f} box-widths below range_low"
    elif p.position > 1:
        note = f"{(p.position - 1):.2f} box-widths above range_high"
    else:
        note = "inside the range"
    lines.append(
        f"  position          : {p.position:+.3f}  ({note})  "
        f"zone={p.zone or '—'}"
    )
```
→ prints as:
```
position          : -3.103  (3.10 box-widths below range_low)  zone=discount
```
Self-explanatory. One small change in the printer only.

### Status
⏳ **Idea — not built.** Small — printer formatting only. No logic change.

---

## 5. ✅ Confirm understanding: `ConsolidationExited` = **complete confirmation**

**Question asked:** *"Is this a complete confirmation of a consolidation?"*

**Answer (for the record):**
**Yes.** `ConsolidationExited` means the range **formed** (confirmed via `min_candles_inside`) **and then exited** (breakout — `exit_hold_bars` consecutive closes on the same side).

Lifecycle:
```
pair_checked accepted
  → started     (candidate — tracking begins)
  → formed      (CONFIRMATION — reached min_candles_inside)
  → exited      (BREAKOUT — exit_hold_bars same-side closes)
```

Three terminal states exist:
| Terminal | Meaning |
|---|---|
| `exited` | Confirmed range broke out (after 2 same-side closes) — **full lifecycle complete** |
| `failed` (early_exit) | Candidate died early — never formed |
| `failed` (stagnated) | Never formed within `max_candidate_bars` |

So `ConsolidationExited` = **"the box was valid AND has now ended."** It is the **most complete form** of a confirmed consolidation.
`formed` alone = confirmed, but breakout not yet happened (still active).
`failed` = never confirmed (no box ever existed).

**Also noted:** `ConsolidationExited` ≠ "just confirmed." Confirmation was the `ConsolidationFormed` event earlier in the sequence. `Exited` is the terminal *conclusion* of a confirmed range.

### Status
✅ **Answered — no code change.** This was a comprehension question; recorded here so it's not re-asked.

---

## 6. ⚠️ Pre-existing observation (not from this session's ideas, but relevant to consolidation)

### `early_exit` with `candles_inside=0` — 22 of 23 failures
From the `consolidation.log` read-through:
- 22 of 23 `ConsolidationFailed` events had `candles_inside=0` and `bars_since_start=2` → **`early_exit`**
- Pattern: pair accepted → `started` (0 inside) → 2 bars close outside → `early_exit`
- In the current 4h downtrend, the tracker is killing candidates on the **3rd bar after anchor** with **zero inside candles ever seen**

**Root cause:** the first post-anchor bar is the "start" bar (not counted as inside). Counting begins on the *next* bar. In a strong trend, the first 2 counted bars can both close outside → `early_exit` before any `candles_inside` is accumulated.

**Proposed fix** (in `consolidation.py`, `_advance_candidate`):
```python
# Don't allow early_exit until the candidate has had a chance to
# receive inside candles. Prevents "fail in 2 bars" in a trend.
if (
    updated.candles_outside_run >= self.exit_hold_bars
    and updated.bars_since_start >= 3
):
    # → early_exit
```
or stricter: `and updated.candles_inside >= 1`.

**Status:** ⏳ **Idea — not built.** Needs a decision: is the "fail-in-2-bars with 0 inside" behavior intended, or should the guard be added? (Related to — but separate from — the "first post-anchor candle" decision from `notes.txt`.)

---

## 🔁 Summary table — what to do tomorrow

| # | Idea | File(s) | Effort | Status |
|---|---|---|---|---|
| 1 | **Range-width regression** — one-off script to find the right `max_range_pips` per TF (uncapped tracker, cap-sweep table) | new `tools/range_regression.py` (one-off) | ~1 file, standalone | ⏳ **To do** — run first |
| 1b | **Per-TF config** — `CONSOLIDATION_CONFIG_BY_TF` + `_make_tracker` reads from it (15m vs 4h caps) | `layer_1.py` | small | ⏳ **After** the regression gives numbers |
| 2 | **Pair label** — include swing indices/types: `pair#2 (swing_high@262→swing_low@263)` | `consolidation.py` (`_pair_label` + 1 call site) | small | ⏳ **To do** |
| 3 | **Anchor readability** — print datetime + price for `anchor_index`/`anchor_unix` | `printer.py` (`_format_consolidation`) | small | ⏳ **To do** |
| 3b | **Inside-candles dictionary** — store candle indices of inside bars on `ConsolidationRecord` | `structures.py` (data) + `consolidation.py` + `printer.py` | **medium — needs decision** | ⏳ **Decision needed** |
| 4 | **Position explanation** — show sign note + zone merged on one line | `printer.py` (`_format_consolidation`) | small | ⏳ **To do** |
| 5 | `ConsolidationExited` = complete confirmation (understanding) | — | — | ✅ **Answered** |
| 6 | **`early_exit` with 0 inside candles** — guard with `bars_since_start >= 3` (or `candles_inside >= 1`) | `consolidation.py` (`_advance_candidate`) | 1 line | ⏳ **Decision needed** |

---

## 📌 Recommended order for tomorrow

1. **Run the range regression script** (`tools/range_regression.py`) → get the width distributions for 15m and 4h + the cap-sweep table.
2. **Decide the caps** from the sweep → implement `CONSOLIDATION_CONFIG_BY_TF` in `layer_1.py` (items 1 + 1b).
3. **Decide the `early_exit` guard** (item 6) — add `bars_since_start >= 3` (recommended) or `candles_inside >= 1` in `consolidation.py`.
4. **Apply the traceability fixes** (items 2, 3, 4) — small printer/logic changes, can be one commit.
5. **Decide on the inside-candles dictionary** (item 3b) — separate, bigger; do after the small ones if you still want it.

---

## ⚠️ Open decisions to make before coding

- [ ] **Cap value for 15m** — from the regression sweep (probably stays ~60)
- [ ] **Cap value for 4h** — from the regression sweep (probably 80–100)
- [ ] **`max_candidate_bars` per TF** — 30 on 15m = 7.5h, 30 on 4h = 5 days — should 4h be larger (e.g. 42)?
- [ ] **`early_exit` guard** — `bars_since_start >= 3` OR `candles_inside >= 1` OR leave as-is?
- [ ] **Inside-candles dictionary** — store on `ConsolidationRecord` (`candles_inside_indices: tuple[int, ...]`) or print-only / drop?
- [ ] **Anchor price in the log** — where does the anchor price come from? (`low_swing_price` / `high_swing_price` — whichever is `pair.end`; the record doesn't currently store `anchor_price` explicitly — may need a new field)

---

## 🗂 Files to touch tomorrow (summary)

```
tools/range_regression.py     NEW      one-off regression script (item 1)
src/logic/consolidation.py    EDIT     _pair_label + _advance_candidate guard (items 2, 6)
src/analysis/layer_1.py       EDIT     CONSOLIDATION_CONFIG_BY_TF + _make_tracker (item 1b)
src/analysis/printer.py       EDIT     anchor datetime + position note (items 3, 4)
src/data_structures/structures.py EDIT  (only if item 3b — inside-candles dict / anchor_price)
```

**Not touched:** `layer_0.py`, `analysis.py`, `events.py`, `mss.py`, `decision.py`, `human_gate.py`, `main.py`.

---

## 🧠 Context to remember

- **Pipeline is clean** — last run: `catch_up done events=18055 elapsed=164.73s`, all 4 log files written, no errors, live bars flowing.
- **`DecisionEngine` returns `WAIT — no current price`** on every run — **unrelated** to consolidation (pre-existing issue in `decision.py`'s price lookup). Separate task, not in this list.
- **`catch_up` is O(n²)** — ~165s for 6 months × 6 TFs. Known cost, not a bug.
- **All consolidation events published to the bus** → `consolidation.log` has the full 6-month catch-up + live events.
- **`CONSOLIDATION_TFS = {"15m", "4h"}`** — other TFs skip Layer1 entirely (no tracker, no events).
- **`Layer1` is coupled to `Layer0`** — `Layer0.__init__` creates `self.layer_1 = Layer1(bus)`; `Layer0.step` calls `layer_1.step(..., pairs=tuple(result.pairs))` once per TF after MSS.

---

*End of notes.*


"""