# src/analysis/printer.py
"""
Event listeners that print analysis events to files.

Files:
    EventPrinter          -> src/analysis/log.log
    LegsPrinter           -> src/analysis/legs.log
    MSSPrinter            -> src/analysis/mss.log
    ConsolidationPrinter  -> src/analysis/consolidation.log

All printers use dedicated loggers and FileHandlers. They set propagate=False,
so event output remains in files and does not flood the terminal.

Consolidation output includes exact SwingPair traceability:

    pair_id:
        Stable identity based on actual source swing candle indexes.

        Example:
            XAUUSDm:4h:262-263

    pair_start / pair_end:
        Exact source swing type, candle index, Unix time, readable UTC time,
        and swing price.

    start_candle / end_candle:
        Optional full OHLC snapshots captured by ConsolidationTracker while
        the source candles remain in the rolling Window.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

from src.analysis.events import Event, EventBus


_DEFAULT_LOG_PATH = Path(__file__).resolve().parent / "log.log"
_LEGS_LOG_PATH = Path(__file__).resolve().parent / "legs.log"
_MSS_LOG_PATH = Path(__file__).resolve().parent / "mss.log"
_CONSOLIDATION_LOG_PATH = (
    Path(__file__).resolve().parent / "consolidation.log"
)

_PRINT_LOGGER = "src.analysis.print"
_LEGS_LOGGER = "src.analysis.legs"
_MSS_LOGGER = "src.analysis.mss"
_CONSOLIDATION_LOGGER = "src.analysis.consolidation"

log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# File handlers
# ═══════════════════════════════════════════════════════════════════

def _ensure_file_handler(
    path: Path,
    logger_name: str,
) -> logging.Logger:
    """
    Attach a FileHandler to logger_name if one does not already target path.

    This is idempotent. Calling wire_printers() more than once does not add
    duplicate handlers for the same log file.
    """
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    target = str(path.resolve())

    for handler in logger.handlers:
        if (
            isinstance(handler, logging.FileHandler)
            and handler.baseFilename == target
        ):
            return logger

    path.parent.mkdir(parents=True, exist_ok=True)

    handler = logging.FileHandler(
        path,
        mode="a",
        encoding="utf-8",
    )

    handler.setFormatter(logging.Formatter(
        "%(asctime)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))

    logger.addHandler(handler)

    return logger


def _ensure_legs_handler(path: Path) -> logging.Logger:
    """Attach/reuse the legs.log handler."""
    return _ensure_file_handler(path, _LEGS_LOGGER)


def _ensure_mss_handler(path: Path) -> logging.Logger:
    """Attach/reuse the mss.log handler."""
    return _ensure_file_handler(path, _MSS_LOGGER)


def _ensure_consolidation_handler(path: Path) -> logging.Logger:
    """Attach/reuse the consolidation.log handler."""
    return _ensure_file_handler(path, _CONSOLIDATION_LOGGER)


# ═══════════════════════════════════════════════════════════════════
# Formatting helpers
# ═══════════════════════════════════════════════════════════════════

def _fmt_optional(
    value,
    fmt: str = "{}",
    none_text: str = "—",
) -> str:
    """Format optional data safely."""
    if value is None:
        return none_text

    try:
        return fmt.format(value)
    except (TypeError, ValueError):
        return str(value)


def _fmt_unix(unix: int | None) -> str:
    """
    Convert Unix seconds to readable UTC time.

    Example:
        1735689600 -> 2025-01-01 00:00 UTC
    """
    if unix is None:
        return "—"

    try:
        return datetime.fromtimestamp(
            unix,
            tz=timezone.utc,
        ).strftime("%Y-%m-%d %H:%M UTC")
    except (OverflowError, OSError, TypeError, ValueError):
        return f"invalid-unix:{unix}"


def _fmt_candle_snapshot(snapshot) -> str:
    """
    Format an optional CandleSnapshotPayload.

    The snapshot is a durable OHLC copy of the exact candle that produced
    pair.start or pair.end.
    """
    if snapshot is None:
        return "—"

    return (
        f"idx={snapshot.index}  "
        f"unix={snapshot.unix_time}  "
        f"({_fmt_unix(snapshot.unix_time)})  "
        f"O={snapshot.open:.5f}  "
        f"H={snapshot.high:.5f}  "
        f"L={snapshot.low:.5f}  "
        f"C={snapshot.close:.5f}  "
        f"volume={snapshot.tick_volume}"
    )


# ═══════════════════════════════════════════════════════════════════
# Consolidation formatter
# ═══════════════════════════════════════════════════════════════════

def _format_consolidation(ev: Event) -> list[str]:
    """
    Format any Consolidation* event.

    Supports:
        ConsolidationPairChecked
        ConsolidationStarted
        ConsolidationFormed
        ConsolidationFailed
        ConsolidationExited
    """
    p = ev.payload
    lines: list[str] = []

    # ── Stable pair identity ──────────────────────────────────
    #
    # pair_id is the permanent pair identity:
    #
    #   XAUUSDm:15m:262-263
    #
    # pair_position / pair_label are useful debugging information but can
    # change after a rolling Window slides.
    pair_id = getattr(p, "pair_id", "") or p.pair_label
    pair_order = getattr(p, "pair_order", "") or "unknown"

    lines.append(f"  pair_id           : {pair_id}")

    lines.append(
        f"  pair_position     : {p.pair_index}  "
        f"label={p.pair_label}"
    )

    lines.append(f"  pair_order        : {pair_order}")

    # ── Exact source swing: pair.start ───────────────────────
    start_index = getattr(p, "pair_start_index", None)
    start_unix = getattr(p, "pair_start_unix", None)
    start_price = getattr(p, "pair_start_price", None)
    start_type = getattr(p, "pair_start_type", None)

    if start_index is not None:
        lines.append(
            f"  pair_start        : "
            f"{_fmt_optional(start_type)}  "
            f"index={_fmt_optional(start_index)}  "
            f"unix={_fmt_optional(start_unix)}  "
            f"({_fmt_unix(start_unix)})  "
            f"price={_fmt_optional(start_price, '{:.5f}')}"
        )

    # ── Exact source swing: pair.end ─────────────────────────
    #
    # pair.end is also the SwingPair anchor.
    end_index = getattr(p, "pair_end_index", None)
    end_unix = getattr(p, "pair_end_unix", None)
    end_price = getattr(p, "pair_end_price", None)
    end_type = getattr(p, "pair_end_type", None)

    if end_index is not None:
        lines.append(
            f"  pair_end          : "
            f"{_fmt_optional(end_type)}  "
            f"index={_fmt_optional(end_index)}  "
            f"unix={_fmt_optional(end_unix)}  "
            f"({_fmt_unix(end_unix)})  "
            f"price={_fmt_optional(end_price, '{:.5f}')}"
        )

    # ── Range box ─────────────────────────────────────────────
    lines.append(
        f"  range             : "
        f"low={_fmt_optional(p.range_low, '{:.5f}')}  "
        f"high={_fmt_optional(p.range_high, '{:.5f}')}  "
        f"pips={_fmt_optional(p.range_pips, '{:.2f}')}"
    )

    # SwingPair.anchor_node is pair.end. end_price is therefore the
    # actual price of the swing/candle where range evaluation begins.
    lines.append(
        f"  anchor            : "
        f"index={_fmt_optional(p.anchor_index)}  "
        f"unix={_fmt_optional(p.anchor_unix)}  "
        f"({_fmt_unix(p.anchor_unix)})  "
        f"price={_fmt_optional(end_price, '{:.5f}')}"
    )

    # ── Optional durable OHLC source candle snapshots ─────────
    start_candle = getattr(p, "pair_start_candle", None)
    end_candle = getattr(p, "pair_end_candle", None)

    if start_candle is not None:
        lines.append(
            f"  start_candle      : {_fmt_candle_snapshot(start_candle)}"
        )

    if end_candle is not None:
        lines.append(
            f"  end_candle        : {_fmt_candle_snapshot(end_candle)}"
        )

    # ── Pair-screening fields ─────────────────────────────────
    if p.check_result is not None:
        lines.append(f"  check_result      : {p.check_result}")

    if p.reason is not None:
        lines.append(f"  reason            : {p.reason}")

    # ── Candidate / confirmed lifecycle ───────────────────────
    if p.state is not None:
        lines.append(f"  state             : {p.state}")

    if p.start_index is not None:
        lines.append(
            f"  started_tracking  : "
            f"index={p.start_index}  "
            f"unix={p.start_unix}  "
            f"({_fmt_unix(p.start_unix)})"
        )

    # ── Counts ────────────────────────────────────────────────
    counters = (
        ("candles_inside", p.candles_inside),
        ("wick_out_count", p.wick_out_count),
        ("equilibrium_touches", p.equilibrium_touches),
        ("candles_outside_run", p.candles_outside_run),
        ("bars_since_start", p.bars_since_start),
    )

    if any(value for _, value in counters):
        lines.append(
            "  counts            : "
            + "  ".join(
                f"{name}={value}"
                for name, value in counters
            )
        )

    if p.outside_run_side is not None:
        lines.append(
            f"  outside_run_side  : {p.outside_run_side}"
        )

    # ── Current price location ─────────────────────────────────
    if p.last_price is not None:
        lines.append(f"  last_price        : {p.last_price:.5f}")

    if p.position is not None:
        # Position describes the price relative to the range:
        #
        #   0.0  = range low
        #   0.5  = equilibrium
        #   1.0  = range high
        #   <0   = below range low
        #   >1   = above range high
        if p.position < 0:
            note = (
                f"{abs(p.position):.2f} box-widths below range_low"
            )
        elif p.position > 1:
            note = (
                f"{p.position - 1:.2f} box-widths above range_high"
            )
        else:
            note = "inside the range"

        lines.append(
            f"  position          : {p.position:+.3f}  "
            f"({note})  "
            f"zone={p.zone or '—'}"
        )

    elif p.zone is not None:
        lines.append(f"  zone              : {p.zone}")

    # ── Terminal exit / failure ───────────────────────────────
    if p.exit_index is not None:
        lines.append(
            f"  exit              : "
            f"index={p.exit_index}  "
            f"unix={p.exit_unix}  "
            f"({_fmt_unix(p.exit_unix)})  "
            f"price={_fmt_optional(p.exit_price, '{:.5f}')}  "
            f"dir={_fmt_optional(p.exit_direction)}"
        )

    if p.fail_reason is not None:
        lines.append(f"  fail_reason       : {p.fail_reason}")

    return lines


# ═══════════════════════════════════════════════════════════════════
# Shared event formatter
# ═══════════════════════════════════════════════════════════════════

def _format(ev: Event) -> str:
    """Format one Event into a readable multi-line log block."""
    p = ev.payload
    lines: list[str] = []

    lines.append(
        f"─── {ev.kind}  {ev.symbol} {ev.tf}  "
        f"unix={ev.unix}  trace={ev.trace_id}"
    )

    if ev.kind in (
        "FirstSwingDetected",
        "SwingHighConfirmed",
        "SwingLowConfirmed",
    ):
        lines.append(f"  index         : {p.index}")
        lines.append(f"  swing_type    : {p.swing_type}")
        lines.append(f"  price         : {p.price:.5f}")
        lines.append(f"  compare       : {p.compare}")
        lines.append(f"  reference_idx : {p.reference_index}")
        lines.append(f"  between_idx   : {p.between_index}")
        lines.append(f"  is_valid      : {p.is_valid}")

    elif ev.kind in (
        "CompressedSwingFormed",
        "CompressedSwingRetired",
    ):
        lines.append(f"  index         : {p.index}")
        lines.append(f"  swing_type    : {p.swing_type}")
        lines.append(f"  price         : {p.price:.5f}")
        lines.append(f"  compare       : {p.compare}")
        lines.append(f"  reference_idx : {p.reference_index}")
        lines.append(f"  collapsed_from: {p.collapsed_from}")

    elif ev.kind == "CandidateLegStarted":
        lines.append(f"  direction     : {p.direction}")
        lines.append(f"  start_price   : {p.start_price:.5f}")
        lines.append(f"  start_unix    : {p.start_unix}")
        lines.append(f"  equilibrium   : {p.equilibrium:.5f}  (initial)")

    elif ev.kind == "CandidateLegExtended":
        lines.append(f"  direction     : {p.direction}")
        lines.append(
            f"  start_price   : {p.start_price:.5f}  "
            f"(unix {p.start_unix})"
        )
        lines.append(
            f"  end_price     : {p.end_price:.5f}  "
            f"(unix {p.end_unix})  ← extended"
        )
        lines.append(f"  equilibrium   : {p.equilibrium:.5f}")
        lines.append(f"  leg_size      : {p.leg_size:.5f}")
        lines.append(f"  duration_bars : {p.duration_bars}")
        lines.append(f"  current_price : {p.current_price:.5f}")
        lines.append(
            f"  zone          : {p.zone}  "
            f"(r={p.retracement_pct:.4f})"
        )

    elif ev.kind == "EquilibriumProjectionUpdated":
        arrow = "↓" if p.direction == "up" else "↑"

        lines.append(f"  leg direction : {p.direction}")
        lines.append(
            f"  leg range     : {p.start_price:.5f} → {p.end_price:.5f}  "
            f"(size {p.leg_size:.5f})"
        )
        lines.append(f"  current price : {p.current_price:.5f}")
        lines.append(f"  old eq        : {p.old_equilibrium:.5f}")
        lines.append(
            f"  NEW eq        : {p.equilibrium:.5f}   "
            f"← live projection"
        )
        lines.append(
            f"  retrace dir   : {p.retrace_direction} {arrow}  "
            f"(price must retrace {p.retrace_direction} "
            f"to {p.equilibrium:.5f})"
        )
        lines.append(
            f"  distance to eq: {p.distance_to_eq:.5f}  "
            f"({p.distance_pct * 100:.2f}% of leg)"
        )
        lines.append(f"  zone          : {p.zone}")

    elif ev.kind == "LegConfirmed":
        lines.append(f"  direction        : {p.direction}")
        lines.append(
            f"  start_price      : {p.start_price:.5f}  "
            f"(unix {p.start_unix})"
        )
        lines.append(
            f"  end_price        : {p.end_price:.5f}  "
            f"(unix {p.end_unix})"
        )
        lines.append(f"  equilibrium      : {p.equilibrium:.5f}")
        lines.append(
            f"  confirmed_at     : {p.confirmed_at_price:.5f}  "
            f"(unix {p.confirmed_at_unix})"
        )
        lines.append(f"  leg_size         : {p.leg_size:.5f}")
        lines.append(f"  duration_bars    : {p.duration_bars}")
        lines.append(f"  confirmation_bars: {p.confirmation_bars}")
        lines.append(f"  started_at_unix  : {p.started_at_unix}")

    elif ev.kind == "LegInvalidated":
        lines.append(f"  direction        : {p.direction}")
        lines.append(
            f"  start_price      : {p.start_price:.5f}  "
            f"(unix {p.start_unix})"
        )
        lines.append(
            f"  end_price        : {p.end_price:.5f}  "
            f"(unix {p.end_unix})"
        )
        lines.append(
            f"  invalidated_at   : {p.invalidated_at_price:.5f}  "
            f"(unix {p.invalidated_at_unix})"
        )
        lines.append(f"  reason           : {p.reason}")

    elif ev.kind == "LegClassified":
        lines.append(f"  direction        : {p.direction}")
        lines.append(
            f"  start_price      : {p.start_price:.5f}  "
            f"(unix {p.start_unix})"
        )
        lines.append(
            f"  end_price        : {p.end_price:.5f}  "
            f"(unix {p.end_unix})"
        )
        lines.append(f"  equilibrium      : {p.equilibrium:.5f}")
        lines.append(
            f"  confirmed_at     : {p.confirmed_at_price:.5f}  "
            f"(unix {p.confirmed_at_unix})"
        )
        lines.append(f"  outcome          : {p.outcome}")
        lines.append(
            f"  outcome_at       : {p.outcome_at_price:.5f}  "
            f"(unix {p.outcome_at_unix})"
        )
        lines.append(f"  outcome_reason   : {p.outcome_reason}")
        lines.append(f"  new_extreme      : {p.new_extreme}")
        lines.append(f"  bars_to_outcome  : {p.bars_to_outcome}")
        lines.append(f"  final_zone       : {p.final_zone}")

    elif ev.kind == "MSSDetected":
        lines.append(f"  direction         : {p.direction}")
        lines.append(f"  structure_level   : {p.structure_level}")
        lines.append(f"  status            : {p.status}")

        lines.append(
            f"  reference_price   : {p.reference_price:.5f}  "
            f"(index {p.reference_index}, unix {p.reference_unix})"
        )

        lines.append(
            f"  trigger_price     : {p.trigger_price:.5f}  "
            f"(index {p.trigger_index}, unix {p.trigger_unix})"
        )

        lines.append(
            f"  target_price      : {p.target_price:.5f}  "
            f"(index {p.target_index}, unix {p.target_unix})"
        )

        lines.append(f"  created_unix      : {p.created_unix}")

        lines.append(
            f"  detected_unix     : {p.detected_unix}  "
            f"(bar index {p.detected_index})"
        )

        if p.status == "confirmed":
            lines.append(
                f"  confirm_price     : "
                f"{_fmt_optional(p.confirm_price, '{:.5f}')}"
            )
            lines.append(
                f"  confirm_index     : "
                f"{_fmt_optional(p.confirm_index)}"
            )
            lines.append(
                f"  confirm_unix      : "
                f"{_fmt_optional(p.confirm_unix)}"
            )

            if p.atr_at_break is not None:
                lines.append(
                    f"  atr_at_break      : {p.atr_at_break:.4f}"
                )

        if p.status == "invalidated" and p.invalidated_reason:
            lines.append(
                f"  invalidated_reason: {p.invalidated_reason}"
            )

    elif ev.kind.startswith("Consolidation"):
        lines.extend(_format_consolidation(ev))

    else:
        lines.append(
            f"  (no formatter for kind {ev.kind!r})"
        )

    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════
# All-event printer
# ═══════════════════════════════════════════════════════════════════

class EventPrinter:
    """Write every supported EventBus event to log.log."""

    KINDS = (
        "FirstSwingDetected",
        "SwingHighConfirmed",
        "SwingLowConfirmed",
        "CompressedSwingFormed",
        "CompressedSwingRetired",
        "CandidateLegStarted",
        "CandidateLegExtended",
        "EquilibriumProjectionUpdated",
        "LegConfirmed",
        "LegInvalidated",
        "LegClassified",
        "MSSDetected",
        "ConsolidationPairChecked",
        "ConsolidationStarted",
        "ConsolidationFormed",
        "ConsolidationFailed",
        "ConsolidationExited",
    )

    def __init__(
        self,
        bus: EventBus,
        *,
        max_per_kind: int | None = None,
        path: Path | None = None,
    ):
        self.bus = bus
        self.max_per_kind = max_per_kind
        self._counts: dict[tuple[str, str, str], int] = {}
        self._log = _ensure_file_handler(
            path or _DEFAULT_LOG_PATH,
            _PRINT_LOGGER,
        )

        for kind in self.KINDS:
            bus.subscribe(kind, self._on_event)

    @classmethod
    def from_events(
        cls,
        events: list[Event],
        *,
        path: Path | None = None,
    ) -> "EventPrinter":
        """Write already-published events without subscribing to a bus."""
        self = cls.__new__(cls)
        self.bus = None
        self.max_per_kind = None
        self._counts = {}
        self._log = _ensure_file_handler(
            path or _DEFAULT_LOG_PATH,
            _PRINT_LOGGER,
        )

        for event in events:
            self._on_event(event)

        return self

    def _on_event(self, ev: Event) -> None:
        if self.max_per_kind is not None:
            key = (ev.symbol, ev.tf, ev.kind)
            count = self._counts.get(key, 0)

            if count >= self.max_per_kind:
                return

            self._counts[key] = count + 1

        self._log.info(_format(ev))


# ═══════════════════════════════════════════════════════════════════
# Legs-only printer
# ═══════════════════════════════════════════════════════════════════

class LegsPrinter:
    """Write only leg-related events to legs.log."""

    KINDS = (
        "CandidateLegStarted",
        "CandidateLegExtended",
        "EquilibriumProjectionUpdated",
        "LegConfirmed",
        "LegInvalidated",
        "LegClassified",
    )

    def __init__(
        self,
        bus: EventBus,
        *,
        max_per_kind: int | None = None,
        path: Path | None = None,
    ):
        self.bus = bus
        self.max_per_kind = max_per_kind
        self._counts: dict[tuple[str, str, str], int] = {}
        self._log = _ensure_legs_handler(
            path or _LEGS_LOG_PATH,
        )

        for kind in self.KINDS:
            bus.subscribe(kind, self._on_event)

    @classmethod
    def from_events(
        cls,
        events: list[Event],
        *,
        path: Path | None = None,
    ) -> "LegsPrinter":
        """Write only historical leg events."""
        self = cls.__new__(cls)
        self.bus = None
        self.max_per_kind = None
        self._counts = {}
        self._log = _ensure_legs_handler(
            path or _LEGS_LOG_PATH,
        )

        allowed = set(cls.KINDS)

        for event in events:
            if event.kind in allowed:
                self._on_event(event)

        return self

    def _on_event(self, ev: Event) -> None:
        if self.max_per_kind is not None:
            key = (ev.symbol, ev.tf, ev.kind)
            count = self._counts.get(key, 0)

            if count >= self.max_per_kind:
                return

            self._counts[key] = count + 1

        self._log.info(_format(ev))


# ═══════════════════════════════════════════════════════════════════
# MSS-only printer
# ═══════════════════════════════════════════════════════════════════

class MSSPrinter:
    """Write only MSS-related events to mss.log."""

    KINDS = ("MSSDetected",)

    def __init__(
        self,
        bus: EventBus,
        *,
        max_per_kind: int | None = None,
        path: Path | None = None,
    ):
        self.bus = bus
        self.max_per_kind = max_per_kind
        self._counts: dict[tuple[str, str, str], int] = {}
        self._log = _ensure_mss_handler(
            path or _MSS_LOG_PATH,
        )

        for kind in self.KINDS:
            bus.subscribe(kind, self._on_event)

    @classmethod
    def from_events(
        cls,
        events: list[Event],
        *,
        path: Path | None = None,
    ) -> "MSSPrinter":
        """Write only historical MSS events."""
        self = cls.__new__(cls)
        self.bus = None
        self.max_per_kind = None
        self._counts = {}
        self._log = _ensure_mss_handler(
            path or _MSS_LOG_PATH,
        )

        allowed = set(cls.KINDS)

        for event in events:
            if event.kind in allowed:
                self._on_event(event)

        return self

    def _on_event(self, ev: Event) -> None:
        if self.max_per_kind is not None:
            key = (ev.symbol, ev.tf, ev.kind)
            count = self._counts.get(key, 0)

            if count >= self.max_per_kind:
                return

            self._counts[key] = count + 1

        self._log.info(_format(ev))


# ═══════════════════════════════════════════════════════════════════
# Consolidation-only printer
# ═══════════════════════════════════════════════════════════════════

class ConsolidationPrinter:
    """Write only consolidation events to consolidation.log."""

    KINDS = (
        "ConsolidationPairChecked",
        "ConsolidationStarted",
        "ConsolidationFormed",
        "ConsolidationFailed",
        "ConsolidationExited",
    )

    def __init__(
        self,
        bus: EventBus,
        *,
        max_per_kind: int | None = None,
        path: Path | None = None,
    ):
        self.bus = bus
        self.max_per_kind = max_per_kind
        self._counts: dict[tuple[str, str, str], int] = {}
        self._log = _ensure_consolidation_handler(
            path or _CONSOLIDATION_LOG_PATH,
        )

        for kind in self.KINDS:
            bus.subscribe(kind, self._on_event)

    @classmethod
    def from_events(
        cls,
        events: list[Event],
        *,
        path: Path | None = None,
    ) -> "ConsolidationPrinter":
        """Write only historical consolidation events."""
        self = cls.__new__(cls)
        self.bus = None
        self.max_per_kind = None
        self._counts = {}
        self._log = _ensure_consolidation_handler(
            path or _CONSOLIDATION_LOG_PATH,
        )

        allowed = set(cls.KINDS)

        for event in events:
            if event.kind in allowed:
                self._on_event(event)

        return self

    def _on_event(self, ev: Event) -> None:
        if self.max_per_kind is not None:
            key = (ev.symbol, ev.tf, ev.kind)
            count = self._counts.get(key, 0)

            if count >= self.max_per_kind:
                return

            self._counts[key] = count + 1

        self._log.info(_format(ev))


# ═══════════════════════════════════════════════════════════════════
# Wiring helper
# ═══════════════════════════════════════════════════════════════════

def wire_printers(
    bus: EventBus,
    *,
    dump_catchup: bool = True,
    subscribe: bool = True,
) -> tuple[
    EventPrinter,
    LegsPrinter,
    MSSPrinter,
    ConsolidationPrinter,
] | None:
    """
    Attach printers.

    Parameters
    ----------
    dump_catchup:
        If True, replay every event already recorded in bus.replay() into
        the four log files immediately. Use this when attaching after
        replay has already finished.

    subscribe:
        If True, create and subscribe live printers so future published
        events are appended to the four log files. Use this before replay
        starts so every replayed event is written as it happens.

    Typical usage
    -------------
    Before historical replay (live visibility during replay)::

        wire_printers(analysis.bus, dump_catchup=False, subscribe=True)
        analysis.catch_up()

    After historical replay (dump once, then live)::

        wire_printers(analysis.bus, dump_catchup=True, subscribe=True)

    Note: calling this twice with subscribe=True creates a second set of
    printer objects subscribed to the bus, so every event would be written
    twice. Call it exactly once per Analysis instance.
    """
    _ensure_file_handler(
        _DEFAULT_LOG_PATH,
        _PRINT_LOGGER,
    )
    _ensure_legs_handler(_LEGS_LOG_PATH)
    _ensure_mss_handler(_MSS_LOG_PATH)
    _ensure_consolidation_handler(_CONSOLIDATION_LOG_PATH)

    if dump_catchup:
        events = bus.replay()

        EventPrinter.from_events(
            events,
            path=_DEFAULT_LOG_PATH,
        )

        LegsPrinter.from_events(
            events,
            path=_LEGS_LOG_PATH,
        )

        MSSPrinter.from_events(
            events,
            path=_MSS_LOG_PATH,
        )

        ConsolidationPrinter.from_events(
            events,
            path=_CONSOLIDATION_LOG_PATH,
        )

        log.info(
            "catch-up events dumped count=%d all=%s legs=%s mss=%s consolidation=%s",
            len(events),
            _DEFAULT_LOG_PATH,
            _LEGS_LOG_PATH,
            _MSS_LOG_PATH,
            _CONSOLIDATION_LOG_PATH,
        )

    if not subscribe:
        return None

    event_printer = EventPrinter(
        bus,
        path=_DEFAULT_LOG_PATH,
    )

    legs_printer = LegsPrinter(
        bus,
        path=_LEGS_LOG_PATH,
    )

    mss_printer = MSSPrinter(
        bus,
        path=_MSS_LOG_PATH,
    )

    consolidation_printer = ConsolidationPrinter(
        bus,
        path=_CONSOLIDATION_LOG_PATH,
    )

    log.info("printers attached; future events append to files")

    return (
        event_printer,
        legs_printer,
        mss_printer,
        consolidation_printer,
    )


__all__ = [
    "EventPrinter",
    "LegsPrinter",
    "MSSPrinter",
    "ConsolidationPrinter",
    "wire_printers",
]