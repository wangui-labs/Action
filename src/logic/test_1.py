# src/logic/test_1.py
"""
Fib A→B evaluation on every confirmed leg, per TF.

Run:
    python -m src.logic.test_1

For each confirmed leg:
    · plot Fib from A (= start_price) to B (= end_price)
    · compute 0.618 / 0.786 OTE band
    · scan subsequent bars for:
        - OTE touched?
        - A broken (price beyond start — leg origin invalidated)?
        - B broken (price beyond end — leg extended, not reversed)?
    · classify: reversal / continuation / neither

Logs to src/logic/fib_legs.log.
"""
from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

LOG_PATH = Path(__file__).parent / "fib_legs.log"

logger = logging.getLogger("logic.test_fib_legs")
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

logging.getLogger("src.logic.fractals").setLevel(logging.WARNING)


from src.interface.connection import Connection
from src.interface.marketwatch import MarketWatch
from src.pipeline.access import bootstrap
from src.pipeline.settings import FALLBACK_SYMBOL, TF_MINUTES
from src.analysis.events import EventBus, Event
from src.logic.fractals import (
    FractalDetector, LegTracker, LegConfirmed,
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
# FIB EVALUATION
# ═══════════════════════════════════════════════════════════════════

def fib_eval(leg: LegConfirmed, bars_after: list) -> dict:
    """
    Evaluate a confirmed leg against subsequent bars.

    Returns dict:
        ote_touched: bool
        ote_first_unix: int | None
        a_broken: bool
        a_broken_unix: int | None
        b_broken: bool
        b_broken_unix: int | None
        classification: "reversal" | "continuation" | "neither"
    """
    # Fib anchors
    A = leg.start_price
    B = leg.end_price
    is_down = leg.direction == "down"

    # Fib levels relative to A→B
    # For a down leg: A=high, B=low. Retracement is UP from B toward A.
    # For an up leg:   A=low, B=high. Retracement is DOWN from B toward A.
    # In both cases, ratio r means price = A + r*(B-A)
    # OTE band is between 0.618 and 0.786 (from A)
    ote_low  = A + 0.786 * (B - A)    # deeper end (closer to B)
    ote_high = A + 0.618 * (B - A)    # shallower end (closer to A)
    if ote_low > ote_high:
        ote_low, ote_high = ote_high, ote_low

    ote_touched: bool = False
    ote_first_unix: int | None = None
    a_broken: bool = False
    a_broken_unix: int | None = None
    b_broken: bool = False
    b_broken_unix: int | None = None

    for bar in bars_after:
        hi, lo = bar.high, bar.low
        u = bar.unix_time

        # OTE touched: any price between ote_low and ote_high
        if not ote_touched:
            if lo <= ote_high and hi >= ote_low:
                ote_touched = True
                ote_first_unix = u

        # A broken (leg origin invalidated)
        if not a_broken:
            if is_down:
                # down leg: A is high. A broken = price exceeds A
                if hi > A:
                    a_broken = True
                    a_broken_unix = u
            else:
                # up leg: A is low. A broken = price drops below A
                if lo < A:
                    a_broken = True
                    a_broken_unix = u

        # B broken (leg extended further, no reversal)
        if not b_broken:
            if is_down:
                # down leg: B is low. B broken = price below B
                if lo < B:
                    b_broken = True
                    b_broken_unix = u
            else:
                # up leg: B is high. B broken = price above B
                if hi > B:
                    b_broken = True
                    b_broken_unix = u

    # Classify
    if b_broken:
        classification = "continuation"   # leg kept going past B
    elif ote_touched and a_broken:
        classification = "reversal"       # retraced to OTE, then broke origin
    elif ote_touched:
        classification = "ote_only"       # hit OTE but didn't reverse
    else:
        classification = "neither"

    return {
        "ote_low":          ote_low,
        "ote_high":         ote_high,
        "ote_touched":      ote_touched,
        "ote_first_unix":   ote_first_unix,
        "a_broken":         a_broken,
        "a_broken_unix":    a_broken_unix,
        "b_broken":         b_broken,
        "b_broken_unix":    b_broken_unix,
        "classification":   classification,
    }


# ═══════════════════════════════════════════════════════════════════
# REPLAY + COLLECT LEGS
# ═══════════════════════════════════════════════════════════════════

def collect_confirmed_legs(layer, symbol: str, tf: str) -> list[LegConfirmed]:
    """Replay all bars, return every LegConfirmed event's payload."""
    bars = layer.bars(symbol, tf)
    if len(bars) < 20:
        return []

    bus = EventBus()
    legs: list[LegConfirmed] = []

    def _collect(ev: Event) -> None:
        legs.append(ev.payload)

    bus.subscribe("LegConfirmed", _collect)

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

    return legs


def evaluate_tf(layer, symbol: str, tf: str) -> dict:
    """
    For one TF, collect all confirmed legs, evaluate each against
    subsequent bars, return aggregate stats.
    """
    bars = layer.bars(symbol, tf)
    if len(bars) < 20:
        logger.info("  TF=%s  (insufficient bars — skip)", tf)
        return {}

    legs = collect_confirmed_legs(layer, symbol, tf)
    if not legs:
        logger.info("  TF=%s  no confirmed legs", tf)
        return {}

    _banner(f"TF={tf}  bars={len(bars)}  legs={len(legs)}")

    # Build unix→bar-index for fast "bars after confirmation"
    by_unix = {b.unix_time: i for i, b in enumerate(bars)}

    stats = {
        "total":           len(legs),
        "ote_touched":     0,
        "a_broken":        0,
        "b_broken":        0,
        "reversal":        0,
        "continuation":    0,
        "ote_only":        0,
        "neither":         0,
        "skipped":         0,
    }

    for i, leg in enumerate(legs, 1):
        confirm_idx = by_unix.get(leg.confirmed_at_unix)
        if confirm_idx is None:
            stats["skipped"] += 1
            continue

        # Bars strictly after confirmation
        bars_after = bars[confirm_idx + 1:]
        if not bars_after:
            stats["skipped"] += 1
            continue

        ev = fib_eval(leg, bars_after)

        stats["ote_touched"]   += int(ev["ote_touched"])
        stats["a_broken"]      += int(ev["a_broken"])
        stats["b_broken"]      += int(ev["b_broken"])
        stats[ev["classification"]] += 1

        # Print details
        logger.info("")
        logger.info("  Leg %d/%d  %s  %-4s", i, len(legs),
                    leg.direction.upper(), "")
        logger.info("    A (start)   : %s   at %s",
                    _fmt_price(leg.start_price),
                    _fmt_dt_unix(leg.start_unix))
        logger.info("    B (end)     : %s   at %s",
                    _fmt_price(leg.end_price),
                    _fmt_dt_unix(leg.end_unix))
        logger.info("    equilibrium : %s   (50%%)",
                    _fmt_price(leg.equilibrium))
        logger.info("    leg_size    : %.3f   duration=%d bars  confirmed after +%d bars",
                    leg.leg_size, leg.duration_bars, leg.confirmation_bars)
        logger.info("")
        logger.info("    Fib anchors : A=%s  B=%s",
                    _fmt_price(leg.start_price), _fmt_price(leg.end_price))
        logger.info("    0.618       : %s", _fmt_price(ev["ote_low"]) if leg.direction == "down" else _fmt_price(A_618(leg)))
        logger.info("    0.786       : %s", _fmt_price(ev["ote_low"]) if leg.direction == "up" else _fmt_price(A_786(leg)))
        logger.info("    OTE band    : %s .. %s",
                    _fmt_price(ev["ote_low"]), _fmt_price(ev["ote_high"]))
        logger.info("")
        logger.info("    OTE touched : %s%s",
                    "YES" if ev["ote_touched"] else "no",
                    f"  first at {_fmt_dt_unix(ev['ote_first_unix'])}"
                    if ev["ote_first_unix"] else "")
        logger.info("    A broken    : %s%s",
                    "YES" if ev["a_broken"] else "no",
                    f"  first at {_fmt_dt_unix(ev['a_broken_unix'])}"
                    if ev["a_broken_unix"] else "")
        logger.info("    B broken    : %s%s",
                    "YES" if ev["b_broken"] else "no",
                    f"  first at {_fmt_dt_unix(ev['b_broken_unix'])}"
                    if ev["b_broken_unix"] else "")
        logger.info("    → classify  : %s", ev["classification"].upper())

    # Summary
    _banner(f"SUMMARY  TF={tf}")
    logger.info("  total legs       : %d", stats["total"])
    logger.info("  skipped          : %d", stats["skipped"])
    logger.info("")
    logger.info("  OTE touched      : %d  (%.0f%% of evaluated)",
                stats["ote_touched"],
                100.0 * stats["ote_touched"] / max(1, stats["total"] - stats["skipped"]))
    logger.info("  A broken         : %d  (leg origin invalidated)",
                stats["a_broken"])
    logger.info("  B broken         : %d  (leg extended further)",
                stats["b_broken"])
    logger.info("")
    logger.info("  reversal         : %d", stats["reversal"])
    logger.info("  continuation     : %d", stats["continuation"])
    logger.info("  ote_only         : %d", stats["ote_only"])
    logger.info("  neither          : %d", stats["neither"])
    logger.info("")

    return stats


def A_618(leg: LegConfirmed) -> float:
    """0.618 level (from A)."""
    return leg.start_price + 0.618 * (leg.end_price - leg.start_price)

def A_786(leg: LegConfirmed) -> float:
    """0.786 level (from A)."""
    return leg.start_price + 0.786 * (leg.end_price - leg.start_price)


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def main() -> int:
    symbol = FALLBACK_SYMBOL
    tfs = ("1m", "5m", "15m", "1h", "4h", "D")
    months = 3

    logger.info("╔" + "═" * 76 + "╗")
    logger.info("║" + "  FIB A→B LEG EVALUATION".ljust(76) + "║")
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

        all_stats = {}
        for tf in tfs:
            all_stats[tf] = evaluate_tf(layer, symbol, tf)

        # Cross-TF summary
        _banner("CROSS-TF SUMMARY")
        logger.info("  %-4s  %-6s  %-6s  %-6s  %-6s  %-10s  %-12s",
                    "TF", "legs", "OTE", "A_brk", "B_brk", "reversal", "continuation")
        logger.info("  " + "-" * 70)
        for tf in tfs:
            s = all_stats.get(tf, {})
            if not s:
                continue
            logger.info("  %-4s  %-6d  %-6d  %-6d  %-6d  %-10d  %-12d",
                        tf, s["total"], s["ote_touched"],
                        s["a_broken"], s["b_broken"],
                        s["reversal"], s["continuation"])
        logger.info("")

    finally:
        try:
            conn.disconnect()
        except Exception:
            logger.exception("disconnect failed")

    logger.info("done. log written to %s", LOG_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())


    #python -m src.logic.test_1