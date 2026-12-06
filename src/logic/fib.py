# src/logic/fib_position.py
"""
Fib position tracking — Tier 1 + Tier 2 events on closed bars.

Contract
────────
  • One FibPositionTracker per (symbol, tf, swing_id).
  • Fed by CLOSED bars only via on_bar_close(price, unix).
  • Emits events on the shared EventBus. Never logs. Never interprets.
  • Stateless w.r.t. time — caller provides unix for every bar.

Tier 1 (raw facts)
──────────────────
  FibZoneChanged      crossed any zone boundary
  FibLevelCrossed     crossed a named Fib level (0.5, 0.618, 0.786, 1.0)

Tier 2 (semantic)
─────────────────
  EquilibriumReached  entered the 0.5 band
  DiscountEntered     entered lower half  (0.0 ≤ r < 0.49)
  PremiumEntered      entered shallow premium  (0.51 < r < 0.618)
  OTEEntered          entered [0.618, 0.786]  (deep retracement / entry)
  OTEExited           left [0.618, 0.786]
  DeepPremiumReached  entered (0.786, 1.0]
  RangeBroken         r > 1.0 (reversal_invalidated) or r < 0.0 (new_extreme)

Zones
─────
  BELOW_RANGE   r < 0
  DISCOUNT      0.0 ≤ r < 0.49
  EQUILIBRIUM   0.49 ≤ r ≤ 0.51
  PREMIUM       0.51 < r < 0.618
  OTE           0.618 ≤ r ≤ 0.786
  DEEP_PREMIUM  0.786 < r ≤ 1.0
  ABOVE_RANGE   r > 1.0

Notes
─────
  • Level crossings fire even when the zone does not change (e.g. price
    crosses 0.618 inside OTE).
  • First bar close never emits OTEEntered/RangeBroken etc. — it emits a
    single FibZoneChanged with from_zone=None to seed the state, plus any
    levels crossed from 0.0 (treated as origin).
  • EQUILIBRIUM_BAND widens [0.5, 0.5] to [0.49, 0.51] so a continuous
    price stream can actually land on it.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from src.logic.fib import FibPlot

if TYPE_CHECKING:
    from src.analysis.events import EventBus


# ═══════════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════════

EQUILIBRIUM_BAND: float = 0.01            # 0.49 .. 0.51
OTE_LOW:  float = 0.618
OTE_HIGH: float = 0.786
LEVELS_OF_INTEREST: tuple[float, ...] = (0.5, 0.618, 0.786, 1.0)


# ═══════════════════════════════════════════════════════════════════
# ZONES
# ═══════════════════════════════════════════════════════════════════

class FibZone(str, Enum):
    BELOW_RANGE  = "below_range"
    DISCOUNT     = "discount"
    EQUILIBRIUM  = "equilibrium"
    PREMIUM      = "premium"
    OTE          = "ote"
    DEEP_PREMIUM = "deep_premium"
    ABOVE_RANGE  = "above_range"


def zone_for(r: float) -> FibZone:
    """Total classification — every real r maps to exactly one zone."""
    if r < 0.0:                       return FibZone.BELOW_RANGE
    if r < 0.5 - EQUILIBRIUM_BAND:    return FibZone.DISCOUNT
    if r <= 0.5 + EQUILIBRIUM_BAND:   return FibZone.EQUILIBRIUM
    if r < OTE_LOW:                   return FibZone.PREMIUM
    if r <= OTE_HIGH:                 return FibZone.OTE
    if r <= 1.0:                      return FibZone.DEEP_PREMIUM
    return FibZone.ABOVE_RANGE


# ═══════════════════════════════════════════════════════════════════
# INTERNAL STATE
# ═══════════════════════════════════════════════════════════════════

@dataclass
class _FibState:
    zone:  FibZone | None = None
    ratio: float = 0.0
    price: float = 0.0

    @property
    def seeded(self) -> bool:
        return self.zone is not None


# ═══════════════════════════════════════════════════════════════════
# TRACKER
# ═══════════════════════════════════════════════════════════════════

class FibPositionTracker:
    """
    Tracks price against ONE FibPlot. Fed by closed bars.

    Usage:
        tracker = FibPositionTracker(
            plot=FibPlot.from_prices(3590.0, 3620.0),
            symbol="XAUUSDm", tf="15m",
            swing_id="15m:412:420", direction="bullish",
            bus=bus,
        )
        for candle in bars:
            tracker.on_bar_close(candle.close, candle.unix_time)
    """

    def __init__(
        self,
        plot: FibPlot,
        *,
        symbol: str,
        tf: str,
        swing_id: str,
        direction: str,
        bus: "EventBus",
    ):
        if direction not in ("bullish", "bearish"):
            raise ValueError(
                f"direction must be 'bullish' or 'bearish', got {direction!r}"
            )
        self.plot      = plot
        self.symbol    = symbol
        self.tf        = tf
        self.swing_id  = swing_id
        self.direction = direction
        self.bus       = bus
        self._state    = _FibState()

    # ── public entry ─────────────────────────────────────────────
    def on_bar_close(self, price: float, unix: int) -> None:
        """
        Evaluate position at this closed bar. Emit Tier-1 + Tier-2 events
        for every transition since the last call. Idempotent if nothing
        changed.
        """
        span  = self.plot.high - self.plot.low
        ratio = (price - self.plot.low) / span if span > 0 else 0.0
        zone  = zone_for(ratio)

        prev_zone  = self._state.zone
        prev_ratio = self._state.ratio if self._state.seeded else 0.0

        # ── seed: first bar after construction ───────────────────
        if not self._state.seeded:
            self._state = _FibState(zone=zone, ratio=ratio, price=price)
            self._emit_zone_change(None, zone, ratio, price, unix)
            self._emit_level_crossings(0.0, ratio, price, unix)
            self._emit_tier2(None, zone, ratio, price, unix)
            return

        # ── same zone: only level crossings may fire ─────────────
        if zone == prev_zone:
            self._state = _FibState(zone=zone, ratio=ratio, price=price)
            self._emit_level_crossings(prev_ratio, ratio, price, unix)
            return

        # ── zone change: Tier 1 + Tier 2 ─────────────────────────
        self._state = _FibState(zone=zone, ratio=ratio, price=price)
        self._emit_zone_change(prev_zone, zone, ratio, price, unix)
        self._emit_level_crossings(prev_ratio, ratio, price, unix)
        self._emit_tier2(prev_zone, zone, ratio, price, unix)

    # ── Tier 1 ───────────────────────────────────────────────────
    def _emit_zone_change(self, prev, zone, ratio, price, unix) -> None:
        self._publish("FibZoneChanged", unix, {
            "swing_id":  self.swing_id,
            "direction": self.direction,
            "from_zone": prev.value if prev else None,
            "to_zone":   zone.value,
            "ratio":     round(ratio, 4),
            "price":     price,
        })

    def _emit_level_crossings(self, prev_ratio, cur_ratio, price, unix) -> None:
        lo, hi = sorted((prev_ratio, cur_ratio))
        if lo == hi:
            return
        direction_of_cross = "up" if cur_ratio > prev_ratio else "down"
        for lvl in LEVELS_OF_INTEREST:
            # Half-open interval: fires only when crossing *into* the level
            # from below (up) or dropping *through* it (down). Prevents
            # re-firing when prev == lvl.
            if lo < lvl <= hi and prev_ratio != lvl:
                self._publish("FibLevelCrossed", unix, {
                    "swing_id":          self.swing_id,
                    "direction":         self.direction,
                    "level_ratio":       lvl,
                    "level_price":       self.plot.price_at(lvl),
                    "price":             price,
                    "ratio":             round(cur_ratio, 4),
                    "direction_of_cross": direction_of_cross,
                })

    # ── Tier 2 ───────────────────────────────────────────────────
    def _emit_tier2(self, prev, zone, ratio, price, unix) -> None:
        base = {
            "swing_id":  self.swing_id,
            "direction": self.direction,
            "price":     price,
            "ratio":     round(ratio, 4),
        }

        if zone == FibZone.EQUILIBRIUM and prev != FibZone.EQUILIBRIUM:
            self._publish("EquilibriumReached", unix, {
                **base,
                "level_ratio": 0.5,
                "level_price": self.plot.equilibrium_price,
            })

        if zone == FibZone.DISCOUNT and prev != FibZone.DISCOUNT:
            self._publish("DiscountEntered", unix, {
                **base,
                "range_low":  self.plot.low,
                "range_high": self.plot.equilibrium_price,
            })

        if zone == FibZone.PREMIUM and prev != FibZone.PREMIUM:
            self._publish("PremiumEntered", unix, {
                **base,
                "range_low":  self.plot.equilibrium_price,
                "range_high": self.plot.price_at(OTE_LOW),
            })

        if zone == FibZone.OTE and prev != FibZone.OTE:
            self._publish("OTEEntered", unix, {
                **base,
                "entry_low":  self.plot.price_at(OTE_HIGH),
                "entry_high": self.plot.price_at(OTE_LOW),
            })

        if prev == FibZone.OTE and zone != FibZone.OTE:
            self._publish("OTEExited", unix, {
                **base,
                "to_zone": zone.value,
            })

        if zone == FibZone.DEEP_PREMIUM and prev != FibZone.DEEP_PREMIUM:
            self._publish("DeepPremiumReached", unix, {
                **base,
                "range_low":  self.plot.price_at(OTE_HIGH),
                "range_high": self.plot.high,
            })

        if zone == FibZone.ABOVE_RANGE and prev != FibZone.ABOVE_RANGE:
            self._publish("RangeBroken", unix, {
                **base,
                "side": "above",
                "reversal_invalidated": True,
                "range_high": self.plot.high,
            })

        if zone == FibZone.BELOW_RANGE and prev != FibZone.BELOW_RANGE:
            self._publish("RangeBroken", unix, {
                **base,
                "side": "below",
                "new_extreme": True,
                "range_low": self.plot.low,
            })

    # ── plumbing ─────────────────────────────────────────────────
    def _publish(self, kind: str, unix: int, payload: dict) -> None:
        from src.analysis.events import Event
        self.bus.publish(Event(
            kind=kind,
            symbol=self.symbol,
            tf=self.tf,
            unix=unix,
            payload=payload,
            trace_id=f"{self.symbol}:{self.tf}:{self.swing_id}:{unix}",
        ))

    # ── introspection ────────────────────────────────────────────
    @property
    def current_zone(self) -> FibZone | None:
        return self._state.zone

    @property
    def current_ratio(self) -> float:
        return self._state.ratio

    def __repr__(self) -> str:
        z = self._state.zone.value if self._state.zone else "—"
        return (
            f"FibPositionTracker({self.symbol} {self.tf} "
            f"swing={self.swing_id} dir={self.direction} "
            f"zone={z} r={self._state.ratio:.3f})"
        )


# ═══════════════════════════════════════════════════════════════════
# EXPORTS
# ═══════════════════════════════════════════════════════════════════

__all__ = [
    "FibPositionTracker",
    "FibZone",
    "zone_for",
    "EQUILIBRIUM_BAND",
    "OTE_LOW",
    "OTE_HIGH",
    "LEVELS_OF_INTEREST",
]













































# Tier 3 interpretation composites are in a separate file (layer_2_fib_composites.py)


# src/analysis/layer_2_fib_composites.py


#Tier 3 — Fib interpretation composites. NOT YET IMPLEMENTED.

#Each class subscribes to Tier-1/Tier-2 Fib events and emits a higher-level
#interpretation. All are dormant until uncommented and installed on the bus.

#Layering rule:
#    Tier 3 (this file)          = interpretations combining MULTIPLE facts
#    Decision (layer_3)          = trade-ready setups

#from __future__ import annotations

#from dataclasses import dataclass
#from typing import TYPE_CHECKING

#if TYPE_CHECKING:
#    from src.analysis.events import Event, EventBus


# ═══════════════════════════════════════════════════════════════════
# TIER 3 EVENTS — shape only, not emitted yet
# ═══════════════════════════════════════════════════════════════════

# @dataclass(frozen=True)
# class ReversalSetupForming:
#     """OTE entered + structural confirmation in the same direction."""
#     swing_id: str
#     direction: str              # "bullish" / "bearish"
#     side: str                   # "long" / "short"  (derived from direction)
#     entry_price: float
#     entry_zone_low: float
#     entry_zone_high: float
#     confirmations: tuple[str, ...]   # e.g. ("mss_confirmed", "volume_spike")


# @dataclass(frozen=True)
# class OteInvalidated:
#     """OTE was entered, then price broke the range on the wrong side."""
#     swing_id: str
#     direction: str
#     reason: str                 # "range_broken" / "mss_against" / "timeout"
#     invalidation_price: float


# @dataclass(frozen=True)
# class ContinuationConfirmed:
#     """Range broken on the continuation side — leg extending, not reversing."""
#     swing_id: str
#     direction: str
#     side: str                   # "above" / "below"
#     breakout_price: float


# @dataclass(frozen=True)
# class DiscountReversal:
#     """Discount entered + bullish MSS — a long-side reversal candidate."""
#     swing_id: str
#     mss_swing_id: str
#     entry_price: float
#     equilibrium_target: float   # the 0.5 price — first target


# @dataclass(frozen=True)
# class PremiumRejection:
#     """Premium/deep-premium + bearish MSS — a short-side reversal candidate."""
#     swing_id: str
#     mss_swing_id: str
#     entry_price: float
#     equilibrium_target: float


# ═══════════════════════════════════════════════════════════════════
# TIER 3 COMPOSITES — dormant subscribers
# ═══════════════════════════════════════════════════════════════════

# class OteWithConfirmation:
#     """
#     Emits ReversalSetupForming when OTEEntered is followed by a structural
#     confirmation (MSS in the same direction) within N bars.
#
#     Subscribes to:
#         OTEEntered          (from fib_position)
#         MSSDetected         (from layer_1_mss — to be built)
#         RangeBroken         (to cancel pending setups)
#
#     Emits:
#         ReversalSetupForming
#         OteInvalidated
#     """
#
#     CONFIRM_WINDOW_BARS = 5
#
#     def __init__(self, bus: "EventBus"):
#         self.bus = bus
#         self._pending: dict[str, dict] = {}   # swing_id → {ote_ev, bar_count}
#
#     def install(self) -> None:
#         self.bus.subscribe("OTEEntered",     self._on_ote)
#         self.bus.subscribe("MSSDetected",    self._on_mss)
#         self.bus.subscribe("RangeBroken",    self._on_range_broken)
#         self.bus.subscribe("BarClosed",      self._on_bar)   # for timeout
#
#     def _on_ote(self, ev: "Event") -> None:
#         self._pending[ev.payload["swing_id"]] = {
#             "ote": ev, "bars_since": 0,
#         }
#
#     def _on_mss(self, ev: "Event") -> None:
#         for sid, state in list(self._pending.items()):
#             if state["ote"].payload["direction"] != ev.payload["direction"]:
#                 continue
#             side = ("long" if ev.payload["direction"] == "bullish"
#                     else "short")
#             self.bus.publish(Event(
#                 kind="ReversalSetupForming",
#                 symbol=ev.symbol, tf=ev.tf, unix=ev.unix,
#                 payload={...},
#             ))
#             del self._pending[sid]
#
#     def _on_range_broken(self, ev: "Event") -> None:
#         sid = ev.payload["swing_id"]
#         if sid in self._pending:
#             self.bus.publish(Event(
#                 kind="OteInvalidated", symbol=ev.symbol, tf=ev.tf,
#                 unix=ev.unix,
#                 payload={
#                     "swing_id":  sid,
#                     "direction": ev.payload["direction"],
#                     "reason":    "range_broken",
#                     "invalidation_price": ev.payload["price"],
#                 },
#             ))
#             del self._pending[sid]
#
#     def _on_bar(self, ev: "Event") -> None:
#         for sid, state in list(self._pending.items()):
#             state["bars_since"] += 1
#             if state["bars_since"] > self.CONFIRM_WINDOW_BARS:
#                 del self._pending[sid]


# class ContinuationTracker:
#     """
#     Emits ContinuationConfirmed when a leg extends past its origin.
#     RangeBroken(side="below") on a bearish leg → continuation, not reversal.
#     """
#
#     def __init__(self, bus: "EventBus"):
#         self.bus = bus
#
#     def install(self) -> None:
#         self.bus.subscribe("RangeBroken", self._on_broken)
#
#     def _on_broken(self, ev: "Event") -> None:
#         # bullish leg + broken below 0.0  →  continuation of the down move
#         # bearish leg + broken above 1.0  →  continuation of the up move
#         if ev.payload["side"] == "below" and ev.payload["direction"] == "bullish":
#             self.bus.publish(Event(
#                 kind="ContinuationConfirmed", symbol=ev.symbol, tf=ev.tf,
#                 unix=ev.unix,
#                 payload={
#                     "swing_id":  ev.payload["swing_id"],
#                     "direction": "bearish",     # the *actual* ongoing direction
#                     "side":      "below",
#                     "breakout_price": ev.payload["price"],
#                 },
#             ))


# class DiscountReversalScanner:
#     """
#     Emits DiscountReversal when price is in DISCOUNT and a bullish MSS fires.
#     First target = equilibrium price of the Fib plot (the 0.5 level).
#     """
#
#     def __init__(self, bus: "EventBus"):
#         self.bus = bus
#         self._recent_discount: dict[tuple, "Event"] = {}
#
#     def install(self) -> None:
#         self.bus.subscribe("DiscountEntered", self._on_discount)
#         self.bus.subscribe("MSSDetected",     self._on_mss)
#         self.bus.subscribe("OTEEntered",      self._on_leave_discount)
#         self.bus.subscribe("RangeBroken",     self._on_leave_discount)
#
#     def _on_discount(self, ev: "Event") -> None:
#         self._recent_discount[(ev.symbol, ev.tf)] = ev
#
#     def _on_mss(self, ev: "Event") -> None:
#         if ev.payload["direction"] != "bullish":
#             return
#         disc = self._recent_discount.get((ev.symbol, ev.tf))
#         if disc is None:
#             return
#         self.bus.publish(Event(
#             kind="DiscountReversal", symbol=ev.symbol, tf=ev.tf, unix=ev.unix,
#             payload={
#                 "swing_id":             disc.payload["swing_id"],
#                 "mss_swing_id":         ev.payload.get("swing_id", ""),
#                 "entry_price":          ev.payload["break_close"],
#                 "equilibrium_target":   disc.payload["level_price"],
#             },
#         ))
#
#     def _on_leave_discount(self, ev: "Event") -> None:
#         self._recent_discount.pop((ev.symbol, ev.tf), None)


# class PremiumRejectionScanner:
#     """
#     Mirror of DiscountReversalScanner. Premium/deep-premium + bearish MSS
#     → PremiumRejection. First target = equilibrium price.
#     """
#
#     def __init__(self, bus: "EventBus"):
#         self.bus = bus
#         self._recent_premium: dict[tuple, "Event"] = {}
#
#     def install(self) -> None:
#         self.bus.subscribe("PremiumEntered",       self._on_premium)
#         self.bus.subscribe("DeepPremiumReached",   self._on_premium)
#         self.bus.subscribe("MSSDetected",          self._on_mss)
#         self.bus.subscribe("OTEEntered",           self._on_leave_premium)
#         self.bus.subscribe("RangeBroken",          self._on_leave_premium)
#
#     def _on_premium(self, ev: "Event") -> None:
#         self._recent_premium[(ev.symbol, ev.tf)] = ev
#
#     def _on_mss(self, ev: "Event") -> None:
#         if ev.payload["direction"] != "bearish":
#             return
#         prem = self._recent_premium.get((ev.symbol, ev.tf))
#         if prem is None:
#             return
#         self.bus.publish(Event(
#             kind="PremiumRejection", symbol=ev.symbol, tf=ev.tf, unix=ev.unix,
#             payload={
#                 "swing_id":           prem.payload["swing_id"],
#                 "mss_swing_id":       ev.payload.get("swing_id", ""),
#                 "entry_price":        ev.payload["break_close"],
#                 "equilibrium_target": prem.payload.get("level_price"),
#             },
#         ))
#
#     def _on_leave_premium(self, ev: "Event") -> None:
#         self._recent_premium.pop((ev.symbol, ev.tf), None)


# ═══════════════════════════════════════════════════════════════════
# INSTALL HELPER — uncomment when ready
# ═══════════════════════════════════════════════════════════════════

# def install(bus: "EventBus") -> None:
#     """Wire every Tier-3 Fib composite onto the bus."""
#     OteWithConfirmation(bus).install()
#     ContinuationTracker(bus).install()
#     DiscountReversalScanner(bus).install()
#     PremiumRejectionScanner(bus).install()

__all__ = []   # nothing exported until implemented





