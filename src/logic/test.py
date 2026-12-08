# src/logic/test.py
"""
Full capability test for fractals.py.

Run:
    python -m src.logic.test

Logs to src/logic/fractals.log (file only — no terminal output).

Exercises:
    1. analyze_full() on all TFs — raw, labeled, compressed, pairs
    2. Replay FractalDetector + LegTracker on all TFs — event counts
    2.5 Projection analysis — EquilibriumProjectionUpdated behavior
    3. Traceability demo on all TFs (bar with LegConfirmed)
    4. FractalPrinter FULL output on all TFs (capped 5 per kind)
    5. Cross-TF summary
    6. equilibrium_price() sanity
    7. Projection accuracy audit
"""
from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

# ── log file — file only, no terminal handler ─────────────────
LOG_PATH = Path(__file__).parent / "fractals.log"

logger = logging.getLogger("logic.test_fractals")
logger.setLevel(logging.DEBUG)
logger.propagate = False
for h in list(logger.handlers):
    logger.removeHandler(h)

_fh = logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")
_fh.setLevel(logging.DEBUG)
_fh.setFormatter(logging.Formatter(
    "%(asctime)s  %(levelname)-5s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
))
logger.addHandler(_fh)

# Route FractalPrinter's output to the same file
print_logger = logging.getLogger("src.logic.fractals.print")
print_logger.setLevel(logging.INFO)
print_logger.propagate = False
for h in list(print_logger.handlers):
    print_logger.removeHandler(h)
print_logger.addHandler(_fh)

# Quiet the fractal module's internal DEBUG logger
logging.getLogger("src.logic.fractals").setLevel(logging.WARNING)


from src.interface.connection import Connection
from src.interface.marketwatch import MarketWatch
from src.pipeline.access import bootstrap
from src.pipeline.settings import FALLBACK_SYMBOL
from src.analysis.events import EventBus, Event
from src.logic.fractals import (
    analyze_full, equilibrium_price,
    FractalDetector, LegTracker, FractalPrinter,
    FullFractalResult, LegConfirmed,
)


# ═══════════════════════════════════════════════════════════════════
# ALL EVENT KINDS — one list, used by every subscriber
# ═══════════════════════════════════════════════════════════════════

ALL_EVENT_KINDS = (
    "FirstSwingDetected",
    "SwingHighConfirmed",
    "SwingLowConfirmed",
    "CompressedSwingFormed",
    "CompressedSwingRetired",
    "CandidateLegStarted",
    "CandidateLegExtended",
    "EquilibriumProjectionUpdated",
    "LegConfirmed",
)

TIER3_KINDS = (
    "CandidateLegStarted",
    "CandidateLegExtended",
    "EquilibriumProjectionUpdated",
    "LegConfirmed",
)


# ═══════════════════════════════════════════════════════════════════
# FORMATTERS
# ═══════════════════════════════════════════════════════════════════

def _fmt_dt(dt) -> str:
    return dt.strftime("%Y-%m-%d %H:%M") if dt else "—"

def _fmt_dt_unix(unix: int) -> str:
    return datetime.fromtimestamp(unix, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")

def _fmt_price(p: float) -> str:
    return f"{p:>10.3f}"

def _banner(text: str) -> None:
    logger.info("=" * 78)
    logger.info(text)
    logger.info("=" * 78)


# ═══════════════════════════════════════════════════════════════════
# SECTION 1 — analyze_full() per TF
# ═══════════════════════════════════════════════════════════════════

def report_analyze_full(layer, symbol: str, tfs: tuple[str, ...]) -> None:
    _banner(f"SECTION 1 — analyze_full()  symbol={symbol}")

    for tf in tfs:
        bars = layer.bars(symbol, tf)
        if len(bars) < 3:
            logger.info("  %-3s  (insufficient bars — skipped)", tf)
            continue

        result: FullFractalResult = analyze_full(bars, verbose=False)

        logger.info("")
        logger.info("  ── TF=%s  bars=%d  %s", tf, len(bars), result.summary())
        logger.info("     range : %s  →  %s",
                    _fmt_dt(bars[0].open_time), _fmt_dt(bars[-1].utc_time))

        if result.compressed:
            logger.info("     last 5 compressed swings:")
            for cs in result.compressed[-5:]:
                tag = "★" if cs.is_valid_extreme else " "
                collapsed = (f" collapsed_from={cs.collapsed_from}"
                             if len(cs.collapsed_from) > 1 else "")
                logger.info(
                    "       %s idx=%-5d %-4s @%s  cmp=%-5s  ref=%s%s",
                    tag, cs.index,
                    cs.swing_type.replace("swing_", "").upper(),
                    _fmt_price(cs.price), cs.compare,
                    cs.reference_index, collapsed,
                )

        if result.pairs:
            logger.info("     last 3 structural pairs:")
            for pair in result.pairs[-3:]:
                logger.info(
                    "       %s → %s  dir=%-4s  amp=%s  dur=%.1fm",
                    _fmt_dt(pair.start.ny_time),
                    _fmt_dt(pair.end.ny_time),
                    pair.direction,
                    _fmt_price(pair.price_amplitude),
                    pair.time_duration_minutes,
                )


# ═══════════════════════════════════════════════════════════════════
# SECTION 2 — Replay: FractalDetector + LegTracker (all event kinds)
# ═══════════════════════════════════════════════════════════════════

def replay_tf(layer, symbol: str, tf: str) -> dict:
    bars = layer.bars(symbol, tf)
    if len(bars) < 10:
        logger.info("  %s %s: not enough bars (%d)", symbol, tf, len(bars))
        return {}

    bus = EventBus()

    counts: dict[str, int] = {}
    confirmed_legs: list[LegConfirmed] = []

    def _count(ev: Event) -> None:
        counts[ev.kind] = counts.get(ev.kind, 0) + 1
        if ev.kind == "LegConfirmed":
            confirmed_legs.append(ev.payload)

    for kind in ALL_EVENT_KINDS:
        bus.subscribe(kind, _count)

    window = layer.window(symbol, tf)
    FractalDetector(symbol=symbol, tf=tf, bus=bus,
                    windows={(symbol, tf): window}).install()
    LegTracker(symbol=symbol, tf=tf, bus=bus,
               windows={(symbol, tf): window}).install()

    for bar in bars:
        bus.publish(Event(
            kind="BarClosed", symbol=symbol, tf=tf,
            unix=bar.unix_time, payload=bar,
            trace_id=f"{symbol}:{tf}:{bar.unix_time}",
        ))

    logger.info("")
    logger.info("  ── Replay TF=%s  bars=%d", tf, len(bars))
    logger.info("     events fired:")
    for kind in sorted(counts.keys()):
        logger.info("       %-30s %d", kind, counts[kind])

    if confirmed_legs:
        logger.info("     last 5 confirmed legs:")
        for leg in confirmed_legs[-5:]:
            logger.info(
                "       %s %-4s  %s → %s  eq=%s  size=%s  "
                "formed=%d  confirmed=+%d",
                _fmt_dt_unix(leg.confirmed_at_unix),
                leg.direction.upper(),
                _fmt_price(leg.start_price), _fmt_price(leg.end_price),
                _fmt_price(leg.equilibrium), _fmt_price(leg.leg_size),
                leg.duration_bars, leg.confirmation_bars,
            )

    return {"counts": counts, "legs": confirmed_legs}


# ═══════════════════════════════════════════════════════════════════
# SECTION 2.5 — Projection analysis (EquilibriumProjectionUpdated)
# ═══════════════════════════════════════════════════════════════════

def projection_analysis(layer, symbol: str, tfs: tuple[str, ...]) -> None:
    """
    For each TF: collect every EquilibriumProjectionUpdated event and
    analyze how the projection level moved over the leg's life.
    """
    _banner("SECTION 2.5 — EquilibriumProjectionUpdated analysis")

    for tf in tfs:
        bars = layer.bars(symbol, tf)
        if len(bars) < 20:
            logger.info("  TF=%s  (insufficient bars — skipped)", tf)
            continue

        # Per-leg projection history: keyed by (start_unix, direction)
        projections_by_leg: dict[tuple[int, str], list[dict]] = {}
        projections_all: list[tuple[Event, dict]] = []

        bus = EventBus()

        def _collect_proj(ev: Event) -> None:
            p = ev.payload
            key = (p["leg_unix_start"], p["direction"])
            projections_by_leg.setdefault(key, []).append(p)
            projections_all.append((ev, p))

        bus.subscribe("EquilibriumProjectionUpdated", _collect_proj)

        window = layer.window(symbol, tf)
        FractalDetector(symbol=symbol, tf=tf, bus=bus,
                        windows={(symbol, tf): window}).install()
        LegTracker(symbol=symbol, tf=tf, bus=bus,
                   windows={(symbol, tf): window}).install()

        for bar in bars:
            bus.publish(Event(
                kind="BarClosed", symbol=symbol, tf=tf,
                unix=bar.unix_time, payload=bar,
                trace_id=f"{symbol}:{tf}:{bar.unix_time}",
            ))

        if not projections_all:
            logger.info("")
            logger.info("  ── TF=%s  (no projections fired)", tf)
            continue

        logger.info("")
        logger.info("  ── TF=%s  projections=%d  legs_with_projections=%d",
                    tf, len(projections_all), len(projections_by_leg))

        # Show up to 3 sample legs with their projection paths
        for key, projs in list(projections_by_leg.items())[-3:]:
            start_unix, direction = key
            first = projs[0]
            last = projs[-1]
            total_delta = last["equilibrium"] - first["equilibrium"]
            logger.info("     leg %s @ %s  dir=%s  projections=%d",
                        _fmt_dt_unix(start_unix),
                        _fmt_dt_unix(first["leg_unix_end"]),
                        direction, len(projs))
            logger.info("       first eq : %s  (from leg %s → %s)",
                        _fmt_price(first["equilibrium"]),
                        _fmt_price(first["start_price"]),
                        _fmt_price(first["end_price"]))
            logger.info("       last  eq : %s  (from leg %s → %s)",
                        _fmt_price(last["equilibrium"]),
                        _fmt_price(last["start_price"]),
                        _fmt_price(last["end_price"]))
            logger.info("       net move : %+.5f  over %d projections",
                        total_delta, len(projs) - 1)
            logger.info("       last dist: %s  (%.2f%% of leg)",
                        _fmt_price(last["distance_to_eq"]),
                        last["distance_pct"] * 100)

        # Cross-check: every projection should be between start and end
        bad = 0
        for ev, p in projections_all:
            lo = min(p["start_price"], p["end_price"])
            hi = max(p["start_price"], p["end_price"])
            if not (lo <= p["equilibrium"] <= hi):
                bad += 1
        logger.info("     sanity: eq between start/end for all projections: %s",
                    "PASS" if bad == 0 else f"FAIL ({bad} out of range)")

        # Cross-check: retrace_direction consistency
        bad_dir = 0
        for ev, p in projections_all:
            expected = "down" if p["direction"] == "up" else "up"
            if p["retrace_direction"] != expected:
                bad_dir += 1
        logger.info("     sanity: retrace_direction correct: %s",
                    "PASS" if bad_dir == 0 else f"FAIL ({bad_dir})")

    logger.info("")


# ═══════════════════════════════════════════════════════════════════
# SECTION 3 — Traceability demo (all TFs, all event kinds)
# ═══════════════════════════════════════════════════════════════════

def demo_traceability(layer, symbol: str, tfs: tuple[str, ...]) -> None:
    """For each TF: show the cascade on the last bar that fired LegConfirmed."""
    for tf in tfs:
        bars = layer.bars(symbol, tf)
        if len(bars) < 20:
            logger.info("  TF=%s  (insufficient bars — skip traceability)", tf)
            continue

        # ── Pass 1: find the last LegConfirmed unix ──────────────
        found_unixs: list[int] = []
        bus1 = EventBus()

        def _on_leg(ev: Event) -> None:
            found_unixs.append(ev.unix)

        bus1.subscribe("LegConfirmed", _on_leg)
        window1 = layer.window(symbol, tf)
        FractalDetector(symbol=symbol, tf=tf, bus=bus1,
                        windows={(symbol, tf): window1}).install()
        LegTracker(symbol=symbol, tf=tf, bus=bus1,
                   windows={(symbol, tf): window1}).install()

        for bar in bars:
            bus1.publish(Event(
                kind="BarClosed", symbol=symbol, tf=tf,
                unix=bar.unix_time, payload=bar,
                trace_id=f"{symbol}:{tf}:{bar.unix_time}",
            ))

        if not found_unixs:
            logger.info("  TF=%s  no LegConfirmed events — skipping", tf)
            continue

        target_unix = found_unixs[-1]
        target_trace = f"{symbol}:{tf}:{target_unix}"

        # ── Pass 2: replay up to the target bar, capture its events ─
        bus2 = EventBus()
        events_all: list[Event] = []

        for kind in ALL_EVENT_KINDS:
            bus2.subscribe(kind, lambda e: events_all.append(e))

        window2 = layer.window(symbol, tf)
        FractalDetector(symbol=symbol, tf=tf, bus=bus2,
                        windows={(symbol, tf): window2}).install()
        LegTracker(symbol=symbol, tf=tf, bus=bus2,
                   windows={(symbol, tf): window2}).install()

        for bar in bars:
            if bar.unix_time > target_unix:
                break
            bus2.publish(Event(
                kind="BarClosed", symbol=symbol, tf=tf,
                unix=bar.unix_time, payload=bar,
                trace_id=f"{symbol}:{tf}:{bar.unix_time}",
            ))

        events_target = [e for e in events_all if e.unix == target_unix]

        _banner(f"SECTION 3 — Traceability  TF={tf}  "
                f"bar={_fmt_dt_unix(target_unix)}")
        logger.info("  trace_id: %s", target_trace)
        logger.info("  events fired by this bar: %d", len(events_target))
        for ev in events_target:
            logger.info("    %-30s  trace=%s", ev.kind, ev.trace_id)


# ═══════════════════════════════════════════════════════════════════
# SECTION 4 — FractalPrinter FULL output (all TFs, capped)
# ═══════════════════════════════════════════════════════════════════

def demo_printer(layer, symbol: str, tfs: tuple[str, ...]) -> None:
    """FULL-style printer for every TF, capped at 5 events per kind per TF."""
    for tf in tfs:
        bars = layer.bars(symbol, tf)
        if len(bars) < 20:
            logger.info("  TF=%s  (insufficient bars — skipping printer)", tf)
            continue

        _banner(f"SECTION 4 — FULL printer  TF={tf}  bars={len(bars)}  "
                f"(last 500 bars, max 5 events per kind — all 9 kinds)")

        bus = EventBus()
        FractalPrinter(bus, max_per_kind=5)

        window = layer.window(symbol, tf)
        FractalDetector(symbol=symbol, tf=tf, bus=bus,
                        windows={(symbol, tf): window}).install()
        LegTracker(symbol=symbol, tf=tf, bus=bus,
                   windows={(symbol, tf): window}).install()

        for bar in bars[-500:]:
            bus.publish(Event(
                kind="BarClosed", symbol=symbol, tf=tf,
                unix=bar.unix_time, payload=bar,
                trace_id=f"{symbol}:{tf}:{bar.unix_time}",
            ))


# ═══════════════════════════════════════════════════════════════════
# SECTION 5 — Cross-TF summary
# ═══════════════════════════════════════════════════════════════════

def cross_tf_summary(layer, symbol: str, tfs: tuple[str, ...]) -> None:
    _banner("SECTION 5 — Cross-TF summary")

    logger.info("  %-4s  %-6s  %-7s  %-11s  %-8s  %-6s  %-8s",
                "TF", "bars", "raw", "compressed", "pairs", "valid", "collapsed")
    logger.info("  " + "-" * 70)

    for tf in tfs:
        bars = layer.bars(symbol, tf)
        if len(bars) < 3:
            logger.info("  %-4s  %-6d  (insufficient bars)", tf, len(bars))
            continue
        r = analyze_full(bars, verbose=False)
        valid = sum(1 for cs in r.compressed if cs.is_valid_extreme)
        collapsed_total = sum(len(cs.collapsed_from) - 1 for cs in r.compressed)
        logger.info("  %-4s  %-6d  %-7d  %-11d  %-8d  %-6d  %-8d",
                    tf, len(bars), len(r.nodes), len(r.compressed),
                    len(r.pairs), valid, collapsed_total)
    logger.info("")


# ═══════════════════════════════════════════════════════════════════
# SECTION 6 — equilibrium_price() sanity
# ═══════════════════════════════════════════════════════════════════

def demo_equilibrium() -> None:
    _banner("SECTION 6 — equilibrium_price() sanity")

    cases = [(100.0, 30.0, 65.0), (30.0, 100.0, 65.0),
             (0.0, 100.0, 50.0), (3790.0, 3796.0, 3793.0)]
    all_ok = True
    for start, end, expected in cases:
        got = equilibrium_price(start, end)
        ok = abs(got - expected) < 1e-9
        all_ok = all_ok and ok
        logger.info("  equilibrium(%g, %g) = %.4f  (expected %.4f)  %s",
                    start, end, got, expected, "✓" if ok else "✗")
    logger.info("  overall: %s", "PASS" if all_ok else "FAIL")
    logger.info("")


# ═══════════════════════════════════════════════════════════════════
# SECTION 7 — Projection accuracy audit
# ═══════════════════════════════════════════════════════════════════

def projection_accuracy_audit(layer, symbol: str, tfs: tuple[str, ...]) -> None:
    """
    For each confirmed leg, find the last EquilibriumProjectionUpdated
    that fired BEFORE confirmation, and measure how close that
    projection was to the actual confirmation price.

    If the projection is accurate, the confirmation price should be
    close to the last projected equilibrium.
    """
    _banner("SECTION 7 — Projection accuracy audit")

    for tf in tfs:
        bars = layer.bars(symbol, tf)
        if len(bars) < 20:
            logger.info("  TF=%s  (insufficient bars — skipped)", tf)
            continue

        # Collect: per-confirmation-trace, the last projection before it
        projections_by_trace: dict[str, dict] = {}
        confirmations: list[LegConfirmed] = []

        bus = EventBus()

        def _on_proj(ev: Event) -> None:
            # Store last projection by the leg it belongs to
            # (identified by start_unix + direction)
            p = ev.payload
            key = f"{p['leg_unix_start']}:{p['direction']}"
            projections_by_trace[key] = p

        def _on_leg(ev: Event) -> None:
            confirmations.append(ev.payload)

        bus.subscribe("EquilibriumProjectionUpdated", _on_proj)
        bus.subscribe("LegConfirmed", _on_leg)

        window = layer.window(symbol, tf)
        FractalDetector(symbol=symbol, tf=tf, bus=bus,
                        windows={(symbol, tf): window}).install()
        LegTracker(symbol=symbol, tf=tf, bus=bus,
                   windows={(symbol, tf): window}).install()

        for bar in bars:
            bus.publish(Event(
                kind="BarClosed", symbol=symbol, tf=tf,
                unix=bar.unix_time, payload=bar,
                trace_id=f"{symbol}:{tf}:{bar.unix_time}",
            ))

        if not confirmations:
            logger.info("  TF=%s  no confirmations — skipping", tf)
            continue

        logger.info("")
        logger.info("  ── TF=%s  confirmations=%d", tf, len(confirmations))

        # Compare each confirmation to its last projection
        errors: list[float] = []
        errors_pct: list[float] = []
        matched = 0
        no_proj = 0

        for leg in confirmations:
            key = f"{leg.start_unix}:{leg.direction}"
            proj = projections_by_trace.get(key)
            if proj is None:
                no_proj += 1
                continue
            matched += 1
            err = abs(leg.confirmed_at_price - proj["equilibrium"])
            err_pct = err / leg.leg_size if leg.leg_size > 0 else 0.0
            errors.append(err)
            errors_pct.append(err_pct)

        if not errors:
            logger.info("     no projections matched to confirmations")
            continue

        avg_err = sum(errors) / len(errors)
        avg_err_pct = sum(errors_pct) / len(errors_pct) * 100
        max_err = max(errors)
        max_err_pct = max(errors_pct) * 100
        min_err = min(errors)
        min_err_pct = min(errors_pct) * 100

        logger.info("     matched     : %d / %d  (no_proj=%d)",
                    matched, len(confirmations), no_proj)
        logger.info("     avg error   : %s  (%.2f%% of leg)",
                    _fmt_price(avg_err), avg_err_pct)
        logger.info("     min error   : %s  (%.2f%%)",
                    _fmt_price(min_err), min_err_pct)
        logger.info("     max error   : %s  (%.2f%%)",
                    _fmt_price(max_err), max_err_pct)

        # Distribution
        buckets = {"<1%": 0, "1-3%": 0, "3-5%": 0, "5-10%": 0, ">10%": 0}
        for e in errors_pct:
            p = e * 100
            if p < 1:     buckets["<1%"] += 1
            elif p < 3:   buckets["1-3%"] += 1
            elif p < 5:   buckets["3-5%"] += 1
            elif p < 10:  buckets["5-10%"] += 1
            else:         buckets[">10%"] += 1
        logger.info("     error dist  :")
        for k, v in buckets.items():
            pct = 100.0 * v / len(errors)
            bar = "█" * int(pct / 2)
            logger.info("       %-6s  %3d  (%5.1f%%)  %s",
                        k, v, pct, bar)

    logger.info("")


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def main() -> int:
    symbol = FALLBACK_SYMBOL
    tfs = ("1m", "5m", "15m", "1h", "4h", "D")
    months = 3

    logger.info("╔" + "═" * 76 + "╗")
    logger.info("║" + "  FRACTALS — FULL CAPABILITY TEST".ljust(76) + "║")
    logger.info("║" + f"  symbol={symbol}  months={months}".ljust(76) + "║")
    logger.info("║" + f"  log → {LOG_PATH}".ljust(76) + "║")
    logger.info("╚" + "═" * 76 + "╝")

    conn = Connection()
    conn._startup()

    try:
        mw = MarketWatch()
        layer = bootstrap(
            conn=conn, mw=mw, symbols=[symbol], tfs=tfs,
            months=months, as_of=datetime.now(timezone.utc),
            attach_live=False,
        )

        report_analyze_full(layer, symbol, tfs)

        _banner("SECTION 2 — Replay: FractalDetector + LegTracker")
        for tf in tfs:
            replay_tf(layer, symbol, tf)

        projection_analysis(layer, symbol, tfs)
        demo_traceability(layer, symbol, tfs)
        demo_printer(layer, symbol, tfs)
        cross_tf_summary(layer, symbol, tfs)
        demo_equilibrium()
        projection_accuracy_audit(layer, symbol, tfs)

    finally:
        try:
            conn.disconnect()
        except Exception:
            logger.exception("disconnect failed")

    logger.info("done. log written to %s", LOG_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())