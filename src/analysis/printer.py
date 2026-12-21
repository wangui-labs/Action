# src/analysis/printer.py
"""
Event listeners that print to FILES.

Four printers, four files, four purposes:

    EventPrinter       → src/analysis/log.log            (every event — full audit trail)
    LegsPrinter        → src/analysis/legs.log           (leg-only events — readable)
    MSSPrinter         → src/analysis/mss.log            (MSS-only events — readable)
    ConsolidationPrinter → src/analysis/consolidation.log (consolidation-only events)

All four attach dedicated FileHandlers to their own loggers and set
propagate=False, so event output never reaches the terminal.

Construction modes:
    EventPrinter(bus)                  → subscribe to a live bus
    EventPrinter.from_events(events)   → one-shot dump (catch-up)

    LegsPrinter(bus)                   → subscribe to a live bus (leg kinds only)
    LegsPrinter.from_events(events)    → one-shot dump (leg kinds only)

    MSSPrinter(bus)                    → subscribe to a live bus (MSS kinds only)
    MSSPrinter.from_events(events)     → one-shot dump (MSS kinds only)

    ConsolidationPrinter(bus)                  → subscribe to a live bus
    ConsolidationPrinter.from_events(events)   → one-shot dump

Wiring:
    from src.analysis.printer import wire_printers
    wire_printers(analysis.bus, dump_catchup=True)
"""
from __future__ import annotations

import logging
from pathlib import Path

from src.analysis.events import Event, EventBus


_DEFAULT_LOG_PATH       = Path(__file__).resolve().parent / "log.log"
_LEGS_LOG_PATH          = Path(__file__).resolve().parent / "legs.log"
_MSS_LOG_PATH           = Path(__file__).resolve().parent / "mss.log"
_CONSOLIDATION_LOG_PATH = Path(__file__).resolve().parent / "consolidation.log"

_PRINT_LOGGER         = "src.analysis.print"
_LEGS_LOGGER          = "src.analysis.legs"
_MSS_LOGGER           = "src.analysis.mss"
_CONSOLIDATION_LOGGER = "src.analysis.consolidation"

log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# FILE HANDLERS
# ═══════════════════════════════════════════════════════════════════

def _ensure_file_handler(path: Path, logger_name: str) -> logging.Logger:
    """Attach a FileHandler to `logger_name` (idempotent)."""
    lg = logging.getLogger(logger_name)
    lg.setLevel(logging.INFO)
    lg.propagate = False                       # keep terminal clean

    target = str(path.resolve())
    for h in lg.handlers:
        if isinstance(h, logging.FileHandler) and h.baseFilename == target:
            return lg

    path.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(path, mode="a", encoding="utf-8")
    fh.setFormatter(logging.Formatter(
        "%(asctime)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))
    lg.addHandler(fh)
    return lg


def _ensure_legs_handler(path: Path) -> logging.Logger:
    """Convenience — attaches the legs.log handler on the legs logger."""
    return _ensure_file_handler(path, _LEGS_LOGGER)


def _ensure_mss_handler(path: Path) -> logging.Logger:
    """Convenience — attaches the mss.log handler on the mss logger."""
    return _ensure_file_handler(path, _MSS_LOGGER)


def _ensure_consolidation_handler(path: Path) -> logging.Logger:
    """Convenience — attaches the consolidation.log handler."""
    return _ensure_file_handler(path, _CONSOLIDATION_LOGGER)


# ═══════════════════════════════════════════════════════════════════
# SHARED FORMATTER
# ═══════════════════════════════════════════════════════════════════

def _fmt_optional(value, fmt: str = "{}", none_text: str = "—") -> str:
    """Format an optional value; fall back to none_text if None."""
    if value is None:
        return none_text
    try:
        return fmt.format(value)
    except (TypeError, ValueError):
        return str(value)


def _format_consolidation(ev: Event) -> list[str]:
    """Field lines for any Consolidation* event."""
    p = ev.payload
    lines: list[str] = []

    lines.append(f"  pair              : {p.pair_label}  (index {p.pair_index})")
    lines.append(
        f"  range             : low={_fmt_optional(p.range_low, '{:.5f}')}  "
        f"high={_fmt_optional(p.range_high, '{:.5f}')}  "
        f"pips={_fmt_optional(p.range_pips, '{:.2f}')}"
    )
    lines.append(
        f"  anchor            : index={_fmt_optional(p.anchor_index)}  "
        f"unix={_fmt_optional(p.anchor_unix)}"
    )

    # pair_checked-only fields
    if p.check_result is not None:
        lines.append(f"  check_result      : {p.check_result}")
    if p.reason is not None:
        lines.append(f"  reason            : {p.reason}")

    # lifecycle fields (started / formed / failed / exited)
    if p.state is not None:
        lines.append(f"  state             : {p.state}")
    if p.start_index is not None:
        lines.append(
            f"  start             : index={p.start_index}  unix={p.start_unix}"
        )

    # counters — only shown if any are non-zero, keeps pair_checked clean
    counters = (
        ("candles_inside", p.candles_inside),
        ("wick_out_count", p.wick_out_count),
        ("equilibrium_touches", p.equilibrium_touches),
        ("candles_outside_run", p.candles_outside_run),
        ("bars_since_start", p.bars_since_start),
    )
    if any(v for _, v in counters):
        lines.append(
            "  counts            : "
            + "  ".join(f"{name}={val}" for name, val in counters)
        )
    if p.outside_run_side is not None:
        lines.append(f"  outside_run_side  : {p.outside_run_side}")

    # current location
    if p.last_price is not None:
        lines.append(f"  last_price        : {p.last_price:.5f}")
    if p.position is not None:
        lines.append(f"  position          : {p.position:.5f}")
    if p.zone is not None:
        lines.append(f"  zone              : {p.zone}")

    # exit / failure
    if p.exit_index is not None:
        lines.append(
            f"  exit              : index={p.exit_index}  unix={p.exit_unix}  "
            f"price={_fmt_optional(p.exit_price, '{:.5f}')}  "
            f"dir={_fmt_optional(p.exit_direction)}"
        )
    if p.fail_reason is not None:
        lines.append(f"  fail_reason       : {p.fail_reason}")

    return lines


def _format(ev: Event) -> str:
    """Format an event into a multi-line block. Pure, no state."""
    p = ev.payload
    lines: list[str] = []
    lines.append(f"─── {ev.kind}  {ev.symbol} {ev.tf}  "
                 f"unix={ev.unix}  trace={ev.trace_id}")

    if ev.kind in ("FirstSwingDetected", "SwingHighConfirmed", "SwingLowConfirmed"):
        lines.append(f"  index         : {p.index}")
        lines.append(f"  swing_type    : {p.swing_type}")
        lines.append(f"  price         : {p.price:.5f}")
        lines.append(f"  compare       : {p.compare}")
        lines.append(f"  reference_idx : {p.reference_index}")
        lines.append(f"  between_idx   : {p.between_index}")
        lines.append(f"  is_valid      : {p.is_valid}")

    elif ev.kind in ("CompressedSwingFormed", "CompressedSwingRetired"):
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
        lines.append(f"  start_price   : {p.start_price:.5f}  (unix {p.start_unix})")
        lines.append(f"  end_price     : {p.end_price:.5f}  (unix {p.end_unix})  ← extended")
        lines.append(f"  equilibrium   : {p.equilibrium:.5f}")
        lines.append(f"  leg_size      : {p.leg_size:.5f}")
        lines.append(f"  duration_bars : {p.duration_bars}")
        lines.append(f"  current_price : {p.current_price:.5f}")
        lines.append(f"  zone          : {p.zone}  (r={p.retracement_pct:.4f})")

    elif ev.kind == "EquilibriumProjectionUpdated":
        arrow = "↓" if p.direction == "up" else "↑"
        lines.append(f"  leg direction : {p.direction}")
        lines.append(f"  leg range     : {p.start_price:.5f} → {p.end_price:.5f}  "
                     f"(size {p.leg_size:.5f})")
        lines.append(f"  current price : {p.current_price:.5f}")
        lines.append(f"  old eq        : {p.old_equilibrium:.5f}")
        lines.append(f"  NEW eq        : {p.equilibrium:.5f}   ← live projection")
        lines.append(f"  retrace dir   : {p.retrace_direction} {arrow}  "
                     f"(price must retrace {p.retrace_direction} to {p.equilibrium:.5f})")
        lines.append(f"  distance to eq: {p.distance_to_eq:.5f}  "
                     f"({p.distance_pct*100:.2f}% of leg)")
        lines.append(f"  zone          : {p.zone}")

    elif ev.kind == "LegConfirmed":
        lines.append(f"  direction        : {p.direction}")
        lines.append(f"  start_price      : {p.start_price:.5f}  (unix {p.start_unix})")
        lines.append(f"  end_price        : {p.end_price:.5f}  (unix {p.end_unix})")
        lines.append(f"  equilibrium      : {p.equilibrium:.5f}")
        lines.append(f"  confirmed_at     : {p.confirmed_at_price:.5f}  (unix {p.confirmed_at_unix})")
        lines.append(f"  leg_size         : {p.leg_size:.5f}")
        lines.append(f"  duration_bars    : {p.duration_bars}")
        lines.append(f"  confirmation_bars: {p.confirmation_bars}")
        lines.append(f"  started_at_unix  : {p.started_at_unix}")

    elif ev.kind == "LegInvalidated":
        lines.append(f"  direction        : {p.direction}")
        lines.append(f"  start_price      : {p.start_price:.5f}  (unix {p.start_unix})")
        lines.append(f"  end_price        : {p.end_price:.5f}  (unix {p.end_unix})")
        lines.append(f"  invalidated_at   : {p.invalidated_at_price:.5f}  "
                     f"(unix {p.invalidated_at_unix})")
        lines.append(f"  reason           : {p.reason}")

    elif ev.kind == "LegClassified":
        lines.append(f"  direction        : {p.direction}")
        lines.append(f"  start_price      : {p.start_price:.5f}  (unix {p.start_unix})")
        lines.append(f"  end_price        : {p.end_price:.5f}  (unix {p.end_unix})")
        lines.append(f"  equilibrium      : {p.equilibrium:.5f}")
        lines.append(f"  confirmed_at     : {p.confirmed_at_price:.5f}  (unix {p.confirmed_at_unix})")
        lines.append(f"  outcome          : {p.outcome}")
        lines.append(f"  outcome_at       : {p.outcome_at_price:.5f}  (unix {p.outcome_at_unix})")
        lines.append(f"  outcome_reason   : {p.outcome_reason}")
        lines.append(f"  new_extreme      : {p.new_extreme}")
        lines.append(f"  bars_to_outcome  : {p.bars_to_outcome}")
        lines.append(f"  final_zone       : {p.final_zone}")

    elif ev.kind == "MSSDetected":
        lines.append(f"  direction         : {p.direction}")
        lines.append(f"  structure_level   : {p.structure_level}")
        lines.append(f"  status            : {p.status}")
        lines.append(f"  reference_price   : {p.reference_price:.5f}  "
                    f"(index {p.reference_index}, unix {p.reference_unix})")
        lines.append(f"  trigger_price     : {p.trigger_price:.5f}  "
                    f"(index {p.trigger_index}, unix {p.trigger_unix})")
        lines.append(f"  target_price      : {p.target_price:.5f}  "
                    f"(index {p.target_index}, unix {p.target_unix})")
        lines.append(f"  created_unix      : {p.created_unix}")
        lines.append(f"  detected_unix     : {p.detected_unix}  "
                    f"(bar index {p.detected_index})")
        if p.status == "confirmed":
            lines.append(f"  confirm_price     : {p.confirm_price:.5f}")
            lines.append(f"  confirm_index     : {p.confirm_index}")
            lines.append(f"  confirm_unix      : {p.confirm_unix}")
            if p.atr_at_break is not None:
                lines.append(f"  atr_at_break      : {p.atr_at_break:.4f}")
        if p.status == "invalidated" and p.invalidated_reason:
            lines.append(f"  invalidated_reason: {p.invalidated_reason}")

    elif ev.kind.startswith("Consolidation"):
        lines.extend(_format_consolidation(ev))

    else:
        lines.append(f"  (no formatter for kind {ev.kind!r})")

    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════
# ALL-EVENTS PRINTER  (log.log)
# ═══════════════════════════════════════════════════════════════════

class EventPrinter:
    """
    Subscribes to every event kind and writes a multi-line record to
    src/analysis/log.log. Does not print to the terminal.

    max_per_kind: cap printed events per (symbol, tf, kind). None = unlimited.
    path:         override the log file location.
    """

    KINDS = (
        "FirstSwingDetected", "SwingHighConfirmed", "SwingLowConfirmed",
        "CompressedSwingFormed", "CompressedSwingRetired",
        "CandidateLegStarted", "CandidateLegExtended",
        "EquilibriumProjectionUpdated", "LegConfirmed", "LegInvalidated",
        "LegClassified",
        "MSSDetected",
        # consolidation pipeline
        "ConsolidationPairChecked", "ConsolidationStarted",
        "ConsolidationFormed", "ConsolidationFailed", "ConsolidationExited",
    )

    def __init__(self, bus: EventBus, *,
                 max_per_kind: int | None = None,
                 path: Path | None = None):
        self.bus = bus
        self.max_per_kind = max_per_kind
        self._counts: dict[tuple[str, str, str], int] = {}
        self._log = _ensure_file_handler(path or _DEFAULT_LOG_PATH, _PRINT_LOGGER)
        for kind in self.KINDS:
            bus.subscribe(kind, self._on_event)

    @classmethod
    def from_events(cls, events: list[Event], *,
                    path: Path | None = None) -> "EventPrinter":
        """Format a list of already-published events to log.log without
        subscribing to a bus. Idempotent — safe to call multiple times."""
        self = cls.__new__(cls)
        self.bus = None
        self.max_per_kind = None
        self._counts = {}
        self._log = _ensure_file_handler(path or _DEFAULT_LOG_PATH, _PRINT_LOGGER)
        for ev in events:
            self._on_event(ev)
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
# LEGS-ONLY PRINTER  (legs.log)
# ═══════════════════════════════════════════════════════════════════

class LegsPrinter:
    """
    Subscribes ONLY to leg-related event kinds and writes them to
    src/analysis/legs.log.

    Reuses the shared _format (single source of truth).
    No swing/compressed-swing noise — pure leg activity.
    """

    KINDS = (
        "CandidateLegStarted", "CandidateLegExtended",
        "EquilibriumProjectionUpdated",
        "LegConfirmed", "LegInvalidated", "LegClassified",
    )

    def __init__(self, bus: EventBus, *,
                 max_per_kind: int | None = None,
                 path: Path | None = None):
        self.bus = bus
        self.max_per_kind = max_per_kind
        self._counts: dict[tuple[str, str, str], int] = {}
        self._log = _ensure_legs_handler(path or _LEGS_LOG_PATH)
        for kind in self.KINDS:
            bus.subscribe(kind, self._on_event)

    @classmethod
    def from_events(cls, events: list[Event], *,
                    path: Path | None = None) -> "LegsPrinter":
        """One-shot dump of leg events only."""
        self = cls.__new__(cls)
        self.bus = None
        self.max_per_kind = None
        self._counts = {}
        self._log = _ensure_legs_handler(path or _LEGS_LOG_PATH)
        allowed = set(cls.KINDS)
        for ev in events:
            if ev.kind in allowed:
                self._on_event(ev)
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
# MSS-ONLY PRINTER  (mss.log)
# ═══════════════════════════════════════════════════════════════════

class MSSPrinter:
    """
    Subscribes ONLY to MSS-related event kinds and writes them to
    src/analysis/mss.log.

    Reuses the shared _format (single source of truth).
    No swing or leg noise — pure MSS activity: candidates + confirmed shifts.
    """

    KINDS = ("MSSDetected",)

    def __init__(self, bus: EventBus, *,
                 max_per_kind: int | None = None,
                 path: Path | None = None):
        self.bus = bus
        self.max_per_kind = max_per_kind
        self._counts: dict[tuple[str, str, str], int] = {}
        self._log = _ensure_mss_handler(path or _MSS_LOG_PATH)
        for kind in self.KINDS:
            bus.subscribe(kind, self._on_event)

    @classmethod
    def from_events(cls, events: list[Event], *,
                    path: Path | None = None) -> "MSSPrinter":
        """One-shot dump of MSS events only."""
        self = cls.__new__(cls)
        self.bus = None
        self.max_per_kind = None
        self._counts = {}
        self._log = _ensure_mss_handler(path or _MSS_LOG_PATH)
        allowed = set(cls.KINDS)
        for ev in events:
            if ev.kind in allowed:
                self._on_event(ev)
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
# CONSOLIDATION-ONLY PRINTER  (consolidation.log)
# ═══════════════════════════════════════════════════════════════════

class ConsolidationPrinter:
    """
    Subscribes ONLY to consolidation-related event kinds and writes them to
    src/analysis/consolidation.log.

    Reuses the shared _format (single source of truth).
    No swing/leg/MSS noise — pure consolidation activity:
    pair checks, candidate starts, formations, failures, exits.
    """

    KINDS = (
        "ConsolidationPairChecked", "ConsolidationStarted",
        "ConsolidationFormed", "ConsolidationFailed", "ConsolidationExited",
    )

    def __init__(self, bus: EventBus, *,
                 max_per_kind: int | None = None,
                 path: Path | None = None):
        self.bus = bus
        self.max_per_kind = max_per_kind
        self._counts: dict[tuple[str, str, str], int] = {}
        self._log = _ensure_consolidation_handler(
            path or _CONSOLIDATION_LOG_PATH
        )
        for kind in self.KINDS:
            bus.subscribe(kind, self._on_event)

    @classmethod
    def from_events(cls, events: list[Event], *,
                    path: Path | None = None) -> "ConsolidationPrinter":
        """One-shot dump of consolidation events only."""
        self = cls.__new__(cls)
        self.bus = None
        self.max_per_kind = None
        self._counts = {}
        self._log = _ensure_consolidation_handler(
            path or _CONSOLIDATION_LOG_PATH
        )
        allowed = set(cls.KINDS)
        for ev in events:
            if ev.kind in allowed:
                self._on_event(ev)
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
# WIRING HELPER
# ═══════════════════════════════════════════════════════════════════

def wire_printers(bus: EventBus, *, dump_catchup: bool = True
                  ) -> tuple[EventPrinter, LegsPrinter, MSSPrinter,
                             ConsolidationPrinter]:
    """
    Attach all four printers (log.log + legs.log + mss.log + consolidation.log).

    If dump_catchup=True, first dumps everything currently on the bus
    (typically the catch-up events from analysis.catch_up) to all four
    files. Live events then append to the same files.

    Idempotent — _ensure_file_handler returns the existing handler if one
    already points at the file.

    Returns the four printer instances so callers can inspect/flush them.
    """
    _ensure_file_handler(_DEFAULT_LOG_PATH, _PRINT_LOGGER)
    _ensure_legs_handler(_LEGS_LOG_PATH)
    _ensure_mss_handler(_MSS_LOG_PATH)
    _ensure_consolidation_handler(_CONSOLIDATION_LOG_PATH)

    if dump_catchup:
        events = bus.replay()
        EventPrinter.from_events(events, path=_DEFAULT_LOG_PATH)
        LegsPrinter.from_events(events, path=_LEGS_LOG_PATH)
        MSSPrinter.from_events(events, path=_MSS_LOG_PATH)
        ConsolidationPrinter.from_events(events, path=_CONSOLIDATION_LOG_PATH)
        log.info(
            "catch-up events dumped  all=%s  legs=%s  mss=%s  consolidation=%s",
            _DEFAULT_LOG_PATH, _LEGS_LOG_PATH, _MSS_LOG_PATH,
            _CONSOLIDATION_LOG_PATH,
        )

    ep = EventPrinter(bus, path=_DEFAULT_LOG_PATH)
    lp = LegsPrinter(bus, path=_LEGS_LOG_PATH)
    mp = MSSPrinter(bus, path=_MSS_LOG_PATH)
    cp = ConsolidationPrinter(bus, path=_CONSOLIDATION_LOG_PATH)
    log.info("printers attached — live events will append")
    return ep, lp, mp, cp


__all__ = [
    "EventPrinter", "LegsPrinter", "MSSPrinter", "ConsolidationPrinter",
    "wire_printers",
]