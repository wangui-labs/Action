# src/pipeline/test.py
"""
Pipeline diagnostic — closed bars only.

Run:
    python -m src.pipeline.test

Validates:
    1. Closed bars are available per TF.
    2. Bars are sequenced (open_time → close_time, no gaps, no overlaps).
    3. Bars are contiguous within each TF (bar[i].close_time == bar[i+1].open_time).
    4. Reconciliation against authoritative backfill is clean (zero drift).
    5. No-lookahead (`as_of`) hides future bars.
"""
from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

LOG_PATH = Path(__file__).parent / "test.log"

logger = logging.getLogger("pipeline.test")
logger.setLevel(logging.DEBUG)
logger.propagate = False

_fh = logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")
_fh.setLevel(logging.DEBUG)
_fh.setFormatter(logging.Formatter(
    "%(asctime)s  %(levelname)-5s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
))
logger.addHandler(_fh)

_ch = logging.StreamHandler(sys.stdout)
_ch.setLevel(logging.DEBUG)
_ch.setFormatter(logging.Formatter("%(message)s"))
logger.addHandler(_ch)


from src.interface.connection import Connection
from src.interface.marketwatch import MarketWatch
from src.pipeline.access import bootstrap, DataLayer
from src.pipeline.settings import FALLBACK_SYMBOL, TF_MINUTES
from src.pipeline.window import depth_for


# ═══════════════════════════════════════════════════════════════════
# FORMATTERS
# ═══════════════════════════════════════════════════════════════════

def _fmt_dt(dt: datetime | None) -> str:
    return dt.strftime("%Y-%m-%d %H:%M") if dt else "—"

def _fmt_price(p: float) -> str:
    return f"{p:>10.3f}"

def _banner(text: str) -> None:
    logger.info("=" * 78)
    logger.info(text)
    logger.info("=" * 78)


# ═══════════════════════════════════════════════════════════════════
# SECTION 1 — what is available
# ═══════════════════════════════════════════════════════════════════

def print_availability(layer: DataLayer, symbol: str, tfs: tuple[str, ...]) -> None:
    _banner(f"AVAILABILITY  symbol={symbol}  TFs={list(tfs)}")

    for tf in tfs:
        bars = layer.bars(symbol, tf)
        expected_min = TF_MINUTES[tf]

        logger.info("  %-3s  depth=%4d  closed=%4d  bar_size=%dm",
                    tf, depth_for(tf), len(bars), expected_min)

        if not bars:
            logger.info("       (empty)")
            continue

        first, last = bars[0], bars[-1]
        logger.info("       range : %s  →  %s",
                    _fmt_dt(first.open_time), _fmt_dt(last.utc_time))
        logger.info("       last  : O=%s H=%s L=%s C=%s  vol=%d",
                    _fmt_price(last.open), _fmt_price(last.high),
                    _fmt_price(last.low),  _fmt_price(last.close),
                    last.tick_volume)
    logger.info("")


# ═══════════════════════════════════════════════════════════════════
# SECTION 2 — sequencing: open_time → close_time, monotonic
# ═══════════════════════════════════════════════════════════════════

def check_sequencing(layer: DataLayer, symbol: str, tfs: tuple[str, ...]) -> None:
    _banner(f"SEQUENCING  (monotonic close_time, OHLC valid)")

    all_ok = True
    for tf in tfs:
        bars = layer.bars(symbol, tf)
        issues: list[str] = []

        if not bars:
            logger.info("  %-3s  (empty — skip)", tf)
            continue

        for i in range(1, len(bars)):
            a, b = bars[i - 1], bars[i]
            if b.utc_time <= a.utc_time:
                issues.append(
                    f"non-monotonic at i={i}: {_fmt_dt(a.utc_time)} → {_fmt_dt(b.utc_time)}"
                )

        for i, c in enumerate(bars):
            if not (c.low <= c.open <= c.high and c.low <= c.close <= c.high):
                issues.append(
                    f"invalid OHLC at i={i} {_fmt_dt(c.utc_time)}: "
                    f"O={c.open:.3f} H={c.high:.3f} L={c.low:.3f} C={c.close:.3f}"
                )

        if issues:
            all_ok = False
            logger.info("  %-3s  ✗ %d issue(s):", tf, len(issues))
            for msg in issues[:10]:
                logger.info("       %s", msg)
            if len(issues) > 10:
                logger.info("       … and %d more", len(issues) - 10)
        else:
            logger.info("  %-3s  ✓ monotonic, valid OHLC (%d bars)", tf, len(bars))

    logger.info("")
    logger.info("  overall: %s", "PASS" if all_ok else "FAIL")
    logger.info("")


# ═══════════════════════════════════════════════════════════════════
# SECTION 3 — contiguity: bar[i].close_time == bar[i+1].open_time
# ═══════════════════════════════════════════════════════════════════

def check_contiguity(layer: DataLayer, symbol: str, tfs: tuple[str, ...]) -> None:
    """
    Contiguity: every bar's close_time should equal the next bar's open_time.

    Exceptions are market gaps (weekend, holiday). We count them but don't
    fail — just report gap count and largest gap.
    """
    _banner("CONTIGUITY  (close of bar N == open of bar N+1, gaps reported)")

    for tf in tfs:
        bars = layer.bars(symbol, tf)
        if len(bars) < 2:
            logger.info("  %-3s  (fewer than 2 bars — skip)", tf)
            continue

        expected = TF_MINUTES[tf] * 60      # seconds
        gaps = 0
        max_gap = 0
        max_gap_at = None

        for i in range(1, len(bars)):
            prev_close = bars[i - 1].utc_time
            this_open  = bars[i].open_time
            delta = (this_open - prev_close).total_seconds()

            if delta != 0:
                gaps += 1
                if delta > max_gap:
                    max_gap = delta
                    max_gap_at = prev_close
                if gaps <= 3:
                    logger.info(
                        "       gap %-3s at %s → %s  (%.0fs)",
                        tf, _fmt_dt(prev_close), _fmt_dt(this_open), delta,
                    )

        if gaps == 0:
            logger.info("  %-3s  ✓ contiguous (%d bars, 0 gaps)", tf, len(bars))
        else:
            logger.info(
                "  %-3s  ⚠ %d gap(s), largest %.0fs at %s",
                tf, gaps, max_gap, _fmt_dt(max_gap_at),
            )
    logger.info("")


# ═══════════════════════════════════════════════════════════════════
# SECTION 4 — reconcile: window vs fresh authoritative
# ═══════════════════════════════════════════════════════════════════

def check_reconcile(layer: DataLayer, symbol: str, tfs: tuple[str, ...]) -> None:
    _banner("RECONCILE  (window vs fresh broker backfill)")

    reports = layer.reconcile(symbol)
    all_clean = True

    for tf in tfs:
        r = reports.get(tf)
        if r is None:
            logger.info("  %-3s  (no report)", tf)
            continue

        if r.changed:
            all_clean = False
            logger.info("  %-3s  ✗ %s", tf, r.summary())
            for when, old, new in r.corrected[:5]:
                logger.info("       corrected %s  C: %.3f → %.3f",
                            _fmt_dt(when), old.close, new.close)
            for when in r.appended[:5]:
                logger.info("       appended  %s", _fmt_dt(when))
        else:
            logger.info("  %-3s  ✓ %s", tf, r.summary())

    logger.info("")
    logger.info("  overall: %s", "PASS" if all_clean else "FAIL")
    logger.info("")


# ═══════════════════════════════════════════════════════════════════
# SECTION 5 — no-lookahead: as_of hides future bars
# ═══════════════════════════════════════════════════════════════════

def check_as_of(layer: DataLayer, symbol: str, tfs: tuple[str, ...]) -> None:
    _banner("AS-OF  (truncated view must hide bars after cutoff)")

    for tf in tfs:
        bars = layer.bars(symbol, tf)
        if len(bars) < 10:
            logger.info("  %-3s  (fewer than 10 bars — skip)", tf)
            continue

        cutoff = bars[-5].utc_time
        truncated = layer.bars(symbol, tf, as_of=cutoff)

        leaked = [b for b in truncated if b.utc_time > cutoff]

        logger.info("  %-3s  full=%d  cutoff=%s  visible=%d",
                    tf, len(bars), _fmt_dt(cutoff), len(truncated))
        if leaked:
            logger.info("       ✗ LEAKED %d bars past cutoff", len(leaked))
        else:
            logger.info("       ✓ no lookahead (0 bars past cutoff)")
    logger.info("")


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def main() -> int:
    symbol = FALLBACK_SYMBOL
    tfs = ("1m", "5m", "15m", "1h", "4h", "D")
    months = 1

    logger.info("╔" + "═" * 76 + "╗")
    logger.info("║" + "  PIPELINE DIAGNOSTIC — CLOSED BARS ONLY".ljust(76) + "║")
    logger.info("║" + f"  symbol={symbol}  months={months}".ljust(76) + "║")
    logger.info("║" + f"  log → {LOG_PATH}".ljust(76) + "║")
    logger.info("╚" + "═" * 76 + "╝")

    logger.info("connecting…")
    conn = Connection()
    conn.connect()

    try:
        mw = MarketWatch()

        layer = bootstrap(
            conn=conn,
            mw=mw,
            symbols=[symbol],
            tfs=tfs,
            months=months,
            as_of=datetime.now(timezone.utc),   # replay-safe: no live feed
        )

        # 1. availability
        print_availability(layer, symbol, tfs)

        # 2. sequencing
        check_sequencing(layer, symbol, tfs)

        # 3. contiguity
        check_contiguity(layer, symbol, tfs)

        # 4. reconcile
        check_reconcile(layer, symbol, tfs)

        # 5. no-lookahead
        check_as_of(layer, symbol, tfs)

    finally:
        try:
            conn.disconnect()
        except Exception:
            logger.exception("disconnect failed")

    logger.info("done. log written to %s", LOG_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())