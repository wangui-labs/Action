# src/analysis/structures.py
"""
Event payloads — the wire contract.

Flat, self-contained: no imports from data_structures, no logic nouns.
Listeners import from here and never touch the engines' internals.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
from enum import Enum


class EventKind(str, Enum):
    FIRST_SWING_DETECTED     = "FirstSwingDetected"
    SWING_HIGH_CONFIRMED     = "SwingHighConfirmed"
    SWING_LOW_CONFIRMED      = "SwingLowConfirmed"
    COMPRESSED_SWING_FORMED  = "CompressedSwingFormed"
    COMPRESSED_SWING_RETIRED = "CompressedSwingRetired"
    CANDIDATE_LEG_STARTED    = "CandidateLegStarted"
    CANDIDATE_LEG_EXTENDED   = "CandidateLegExtended"
    EQUILIBRIUM_PROJECTION   = "EquilibriumProjectionUpdated"
    LEG_CONFIRMED            = "LegConfirmed"
    LEG_INVALIDATED          = "LegInvalidated"
    LEG_CLASSIFIED           = "LegClassified"
    MSS_DETECTED             = "MSSDetected"

    CONSOLIDATION_PAIR_CHECKED = "ConsolidationPairChecked"
    CONSOLIDATION_STARTED      = "ConsolidationStarted"
    CONSOLIDATION_FORMED       = "ConsolidationFormed"
    CONSOLIDATION_FAILED       = "ConsolidationFailed"
    CONSOLIDATION_EXITED       = "ConsolidationExited"


# ═══════════════════════════════════════════════════════════════════
# SWING PAYLOADS (Tier 1 + Tier 2)
# ═══════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class SwingDetectedPayload:
    index: int
    price: float
    swing_type: str
    compare: str
    reference_index: int | None
    between_index: int | None
    is_valid: bool
    unix_time: int


@dataclass(frozen=True)
class CompressedSwingPayload:
    index: int
    price: float
    swing_type: str
    compare: str
    reference_index: int | None
    collapsed_from: tuple[int, ...]
    unix_time: int


# ═══════════════════════════════════════════════════════════════════
# LEG PAYLOADS (Tier 3)
# ═══════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class CandidateLegStartedPayload:
    symbol: str
    tf: str
    direction: str
    start_price: float
    start_unix: int
    equilibrium: float
    started_at_unix: int


@dataclass(frozen=True)
class CandidateLegExtendedPayload:
    symbol: str
    tf: str
    direction: str
    start_price: float
    start_unix: int
    end_price: float
    end_unix: int
    equilibrium: float
    leg_size: float
    duration_bars: int
    # ── zone context (added) ────────────────────────────────
    current_price: float
    zone: str                  # discount | equilibrium | premium | beyond_b | beyond_a
    retracement_pct: float     # r ∈ [0,1] at current_price


@dataclass(frozen=True)
class EquilibriumProjectionPayload:
    symbol: str
    tf: str
    direction: str
    start_price: float
    end_price: float
    current_price: float
    leg_size: float
    old_equilibrium: float
    equilibrium: float
    retrace_direction: str
    distance_to_eq: float
    distance_pct: float
    leg_unix_start: int
    leg_unix_end: int
    # ── zone context (added) ────────────────────────────────
    zone: str


@dataclass(frozen=True)
class LegConfirmedPayload:
    symbol: str
    tf: str
    direction: str
    start_price: float
    end_price: float
    start_unix: int
    end_unix: int
    confirmed_at_price: float
    confirmed_at_unix: int
    equilibrium: float
    leg_size: float
    duration_bars: int
    confirmation_bars: int
    started_at_unix: int


@dataclass(frozen=True)
class LegInvalidatedPayload:
    symbol: str
    tf: str
    direction: str
    start_price: float
    end_price: float
    start_unix: int
    end_unix: int
    invalidated_at_price: float
    invalidated_at_unix: int
    reason: str


@dataclass(frozen=True)
class LegClassifiedPayload:
    """
    Emitted after a confirmed leg resolves — via A-break (reversal),
    B-break (continuation), or supersession by a newer confirmation.
    """
    symbol: str
    tf: str
    direction: str
    start_price: float          # A (origin)
    end_price: float            # B (extreme)
    start_unix: int
    end_unix: int
    confirmed_at_price: float
    confirmed_at_unix: int
    equilibrium: float

    outcome: str                # continuation | reversal | neither
    outcome_at_price: float
    outcome_at_unix: int
    outcome_reason: str         # b_broken_held | a_broken_held | superseded_by_new_confirmation
    new_extreme: bool
    bars_to_outcome: int
    final_zone: str             # zone at outcome time

@dataclass(frozen=True)
class MSSDetectedPayload:
    """
    One MSS observation — pending, confirmed, expired, or invalidated.

    status values:
        "pending"      the sweep happened — watching for a close past target
        "confirmed"    a close passed the target
        "expired"      7-day window passed without a break
        "invalidated"  replaced by a newer candidate (same direction)
    """
    symbol: str
    tf: str
    direction: str              # "bullish" | "bearish"
    structure_level: str        # "internal" (external later)
    status: str                 # "pending" | "confirmed" | "expired" | "invalidated"

    reference_price: float
    reference_index: int
    reference_unix: int

    trigger_price: float
    trigger_index: int
    trigger_unix: int

    target_price: float
    target_index: int
    target_unix: int

    created_unix: int
    detected_unix: int
    detected_index: int

    confirm_price: float | None
    confirm_index: int | None
    confirm_unix: int | None
    atr_at_break: float | None
    invalidated_reason: str | None


@dataclass(frozen=True)
class CandleSnapshotPayload:
    """
    Flat, immutable OHLC copy for event logging.

    This is intentionally separate from data_structures.CandleSnapshot.
    analysis/structures.py remains a self-contained wire contract and does
    not import logic or data-structure classes.
    """
    index: int
    unix_time: int
    open: float
    high: float
    low: float
    close: float
    tick_volume: int

    def describe(self) -> str:
        """Human-readable OHLC summary for logs."""
        return (
            f"idx={self.index} unix={self.unix_time} "
            f"O={self.open:.5f} H={self.high:.5f} "
            f"L={self.low:.5f} C={self.close:.5f} "
            f"volume={self.tick_volume}"
        )




@dataclass(frozen=True)
class ConsolidationPayload:
    """
    One consolidation event — pair_checked, started, formed, failed, exited.

    Flat and self-contained. This payload is what Layer 1 publishes onto
    the EventBus and what printers/listeners consume.

    Pair identity:
        pair_index:
            Temporary list position at the moment this pair was checked.

        pair_id:
            Stable identity based on actual source swing candles.

            Example:
                XAUUSDm:15m:262-263

        pair_order:
            Real chronological sequence.

            Example:
                swing_high -> swing_low
    """

    # ── Event identity ────────────────────────────────────────
    symbol: str
    tf: str
    kind: str

    # ── Existing pair/list-position fields ────────────────────
    pair_index: int
    pair_label: str

    # ── Stable actual pair identity ────────────────────────────
    pair_id: str = ""
    pair_order: str = ""

    # ── Actual source swing: pair.start ────────────────────────
    pair_start_index: Optional[int] = None
    pair_start_unix: Optional[int] = None
    pair_start_price: Optional[float] = None
    pair_start_type: Optional[str] = None

    # ── Actual source swing: pair.end / pair anchor ────────────
    pair_end_index: Optional[int] = None
    pair_end_unix: Optional[int] = None
    pair_end_price: Optional[float] = None
    pair_end_type: Optional[str] = None

    # Optional permanent copies of source swing candles.
    pair_start_candle: Optional[CandleSnapshotPayload] = None
    pair_end_candle: Optional[CandleSnapshotPayload] = None

    # ── Range box ──────────────────────────────────────────────
    range_low: Optional[float] = None
    range_high: Optional[float] = None
    range_pips: Optional[float] = None

    # ── Anchor ─────────────────────────────────────────────────
    anchor_index: Optional[int] = None
    anchor_unix: Optional[int] = None

    # ── pair_checked-only fields ───────────────────────────────
    check_result: Optional[str] = None
    reason: Optional[str] = None

    # ── Lifecycle state ────────────────────────────────────────
    state: Optional[str] = None
    start_index: Optional[int] = None
    start_unix: Optional[int] = None

    # ── Counts ─────────────────────────────────────────────────
    candles_inside: int = 0
    wick_out_count: int = 0
    equilibrium_touches: int = 0
    candles_outside_run: int = 0
    outside_run_side: Optional[str] = None
    bars_since_start: int = 0

    # ── Current price location ─────────────────────────────────
    last_price: Optional[float] = None
    position: Optional[float] = None
    zone: Optional[str] = None

    # ── Exit / failure ─────────────────────────────────────────
    exit_index: Optional[int] = None
    exit_unix: Optional[int] = None
    exit_price: Optional[float] = None
    exit_direction: Optional[str] = None
    fail_reason: Optional[str] = None







__all__ = [
    "EventKind",
    "SwingDetectedPayload", "CompressedSwingPayload",
    "CandidateLegStartedPayload", "CandidateLegExtendedPayload",
    "EquilibriumProjectionPayload", "LegConfirmedPayload",
    "LegInvalidatedPayload", "LegClassifiedPayload",
    "MSSDetectedPayload",
    "CandleSnapshotPayload",
    "ConsolidationPayload",
]
