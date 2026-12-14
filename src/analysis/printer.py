# src/analysis/printer.py
"""
Event listeners that print to a FILE (src/analysis/log.log).

Output only. No logic. No state beyond per-kind counters.

The printer attaches a dedicated FileHandler to logger "src.analysis.print"
and sets propagate=False, so event output never reaches the terminal.

Two construction modes:
    EventPrinter(bus)                  → subscribe to a live bus
    EventPrinter.from_events(events)   → one-shot dump (used for catch-up)

    from src.analysis.printer import EventPrinter
    analysis = Analysis(layer, listeners=[EventPrinter])
"""
from __future__ import annotations

import logging
from pathlib import Path

from src.analysis.events import Event, EventBus


_DEFAULT_LOG_PATH = Path(__file__).resolve().parent / "log.log"
_PRINT_LOGGER = "src.analysis.print"


def _ensure_file_handler(path: Path) -> logging.Logger:
    """Attach a FileHandler to logger 'src.analysis.print' (idempotent)."""
    lg = logging.getLogger(_PRINT_LOGGER)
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
    )

    def __init__(self, bus: EventBus, *,
                 max_per_kind: int | None = None,
                 path: Path | None = None):
        self.bus = bus
        self.max_per_kind = max_per_kind
        self._counts: dict[tuple[str, str, str], int] = {}
        self._log = _ensure_file_handler(path or _DEFAULT_LOG_PATH)
        for kind in self.KINDS:
            bus.subscribe(kind, self._on_event)

    # ── one-shot dump (used for catch-up) ────────────────────
    @classmethod
    def from_events(cls, events: list[Event], *,
                    path: Path | None = None) -> "EventPrinter":
        """
        Format a list of already-published events to log.log without
        subscribing to a bus. Idempotent — safe to call multiple times.
        """
        self = cls.__new__(cls)
        self.bus = None
        self.max_per_kind = None
        self._counts = {}
        self._log = _ensure_file_handler(path or _DEFAULT_LOG_PATH)
        for ev in events:
            self._on_event(ev)
        return self

    # ── formatting ───────────────────────────────────────────
    def _on_event(self, ev: Event) -> None:
        if self.max_per_kind is not None:
            key = (ev.symbol, ev.tf, ev.kind)
            count = self._counts.get(key, 0)
            if count >= self.max_per_kind:
                return
            self._counts[key] = count + 1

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

        self._log.info("\n".join(lines))


__all__ = ["EventPrinter"]