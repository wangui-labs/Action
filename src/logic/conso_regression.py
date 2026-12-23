# src/logic/conso_regression.py
"""
ONE-SHOT consolidation swing-pair time-in-range regression for 15m and 4h.

Focused windows:
    15m : 25-75  width, in 10-unit buckets
    4h  : 75-150 width, in 5-unit buckets

For every swing pair it measures:
    - pair width (|high - low| in price units)
    - how many regular closed candles of that timeframe stayed fully
      inside the range after the pair formed, before price closed outside.

Also reports how many pairs per bucket meet the minimum 8-inside-candles
requirement.

Run:
    python -m src.logic.conso_regression

Writes: src/logic/conso.log
Delete when done.
"""
from __future__ import annotations

import logging
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("conso_regression")

_LOG_PATH = Path(__file__).resolve().parent / "conso.log"

TARGET_TFS = ("15m", "4h")
DEPTH_BY_TF = {
    "1m": 2000, "5m": 4320, "15m": 1440,
    "1h": 2160, "4h": 540, "D": 90,
}

MAX_WATCH_BARS = 200

# Minimum inside candles required for a pair to be considered a real
# consolidation candidate.
MIN_INSIDE_CANDLES = 8

# Focused windows per timeframe.
# 15m: 25-75 in 10-unit buckets
# 4h : 75-150 in 5-unit buckets
FOCUS_BUCKETS = {
    "15m": [(lo, lo + 10) for lo in range(25, 75, 10)],
    "4h":  [(lo, lo + 5)  for lo in range(75, 150, 5)],
}

# Fallback coarse buckets (whole distribution) so the log still shows
# context even when a timeframe has no pairs inside its focus window.
COARSE_BUCKETS = [
    (0, 25), (25, 50), (50, 75), (75, 100),
    (100, 150), (150, 200), (200, 300), (300, 500),
]


# ═══════════════════════════════════════════════════════════════════
# Data
# ═══════════════════════════════════════════════════════════════════

@dataclass
class Swing:
    index: int
    unix: int
    price: float
    swing_type: str  # "swing_high" | "swing_low"


@dataclass
class ActiveRange:
    pair_id: str
    tf: str
    low: float
    high: float
    width: float
    started_index: int
    candles_inside: int = 0
    bars_watched: int = 0
    closed: bool = False
    exit_index: int | None = None
    exit_price: float | None = None


@dataclass
class PairResult:
    symbol: str
    tf: str
    pair_id: str
    pair_order: str
    range_low: float
    range_high: float
    width: float
    candles_inside: int
    bars_watched: int
    closed: bool
    exit_index: int | None
    exit_price: float | None


# ═══════════════════════════════════════════════════════════════════
# PairBuilder
# ═══════════════════════════════════════════════════════════════════

class PairBuilder:
    def __init__(self):
        self._last_high: Swing | None = None
        self._last_low: Swing | None = None

    def add_swing(self, sw: Swing) -> tuple[str, Swing, Swing] | None:
        if sw.swing_type == "swing_high":
            self._last_high = sw
            if self._last_low is not None:
                return ("swing_low -> swing_high", self._last_low, self._last_high)
        elif sw.swing_type == "swing_low":
            self._last_low = sw
            if self._last_high is not None:
                return ("swing_high -> swing_low", self._last_high, self._last_low)
        return None


# ═══════════════════════════════════════════════════════════════════
# Recorder + tracker
# ═══════════════════════════════════════════════════════════════════

class ConsoRegressionRecorder:
    def __init__(self, path: Path | None = None):
        self._path = path or _LOG_PATH
        self._results: list[PairResult] = []
        self._open: dict[tuple[str, str], list[ActiveRange]] = defaultdict(list)
        self._builders: dict[tuple[str, str], PairBuilder] = {}
        self._pending_order: dict[str, tuple[str, str]] = {}

    # ── swing input ──────────────────────────────────────────
    def on_swing(self, symbol: str, tf: str, sw: Swing) -> None:
        if tf not in TARGET_TFS:
            return

        key = (symbol, tf)
        builder = self._builders.setdefault(key, PairBuilder())
        formed = builder.add_swing(sw)
        if formed is None:
            return

        order, start, end = formed
        if start.price < end.price:
            low, high = start.price, end.price
        else:
            low, high = end.price, start.price

        width = abs(high - low)
        pair_id = f"{symbol}:{tf}:{start.index}-{end.index}"

        active = ActiveRange(
            pair_id=pair_id, tf=tf,
            low=low, high=high, width=width,
            started_index=sw.index,
        )
        self._open[key].append(active)
        self._pending_order[pair_id] = (symbol, order)

    # ── candle input ─────────────────────────────────────────
    def on_candle(self, symbol: str, tf: str, candle) -> None:
        if tf not in TARGET_TFS:
            return

        key = (symbol, tf)
        open_list = self._open.get(key)
        if not open_list:
            return

        still_open: list[ActiveRange] = []
        for rng in open_list:
            if rng.closed:
                continue

            if candle.index <= rng.started_index:
                still_open.append(rng)
                continue

            rng.bars_watched += 1

            high_in = rng.low <= candle.high <= rng.high
            low_in = rng.low <= candle.low <= rng.high
            close_in = rng.low <= candle.close <= rng.high

            if high_in and low_in and close_in:
                rng.candles_inside += 1
            elif not close_in:
                rng.closed = True
                rng.exit_index = candle.index
                rng.exit_price = candle.close
                self._finalize(symbol, rng)
                continue

            if rng.bars_watched >= MAX_WATCH_BARS:
                self._finalize(symbol, rng)
                continue

            still_open.append(rng)

        self._open[key] = still_open

    def _finalize(self, symbol: str, rng: ActiveRange) -> None:
        _, order = self._pending_order.pop(rng.pair_id, (symbol, ""))
        self._results.append(PairResult(
            symbol=symbol, tf=rng.tf, pair_id=rng.pair_id,
            pair_order=order,
            range_low=rng.low, range_high=rng.high, width=rng.width,
            candles_inside=rng.candles_inside,
            bars_watched=rng.bars_watched,
            closed=rng.closed,
            exit_index=rng.exit_index,
            exit_price=rng.exit_price,
        ))

    def finalize_open(self) -> None:
        for (symbol, _tf), lst in self._open.items():
            for rng in lst:
                if not rng.closed:
                    self._finalize(symbol, rng)
        self._open.clear()

    # ── report ───────────────────────────────────────────────
    def flush(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(self._build_report(), encoding="utf-8")
        except OSError:
            log.exception("failed to write %s", self._path)

    def _build_report(self) -> str:
        lines: list[str] = []
        lines.append("=" * 78)
        lines.append("CONSOLIDATION SWING-PAIR TIME-IN-RANGE  (15m and 4h)")
        lines.append(f"total pairs measured: {len(self._results)}")
        lines.append(f"minimum inside candles required: {MIN_INSIDE_CANDLES}")
        lines.append("=" * 78)

        if not self._results:
            lines.append("\n(no pairs measured yet)")
            return "\n".join(lines) + "\n"

        by_tf: dict[str, list[PairResult]] = defaultdict(list)
        for r in self._results:
            by_tf[r.tf].append(r)

        for tf in TARGET_TFS:
            rows = by_tf.get(tf, [])
            lines.append("")
            lines.append("─" * 78)
            lines.append(f"TIMEFRAME {tf}   pairs={len(rows)}")
            lines.append("─" * 78)

            if not rows:
                lines.append("  (no pairs)")
                continue

            ins = sorted(r.candles_inside for r in rows)
            n = len(ins)
            lines.append("  candles_inside:")
            lines.append(
                f"    min={ins[0]}  p25={_pct(ins,25):.1f}  "
                f"median={_pct(ins,50):.1f}  p75={_pct(ins,75):.1f}  "
                f"p90={_pct(ins,90):.1f}  max={ins[-1]}  "
                f"mean={sum(ins)/n:.2f}"
            )

            w = sorted(r.width for r in rows)
            lines.append("  pair width:")
            lines.append(
                f"    min={w[0]:.2f}  p25={_pct(w,25):.2f}  "
                f"median={_pct(w,50):.2f}  p75={_pct(w,75):.2f}  "
                f"max={w[-1]:.2f}"
            )

            # ── Focused buckets ──────────────────────────────
            focus = FOCUS_BUCKETS[tf]
            lines.append("")
            lines.append(
                f"  FOCUSED BUCKETS for {tf} "
                f"({focus[0][0]:.0f}-{focus[-1][1]:.0f}, "
                f"step {focus[0][1] - focus[0][0]:.0f}):"
            )
            lines.append(
                "    width_band       pairs   med_in   mean_in   p75_in   "
                "med_bars   >=MIN%   closed%"
            )

            best = None
            for lo, hi in focus:
                sub = [r for r in rows if lo <= r.width < hi]
                if not sub:
                    lines.append(
                        f"    {lo:>5.0f}-{hi:<5.0f}  {0:>7}   "
                        f"{'-':>6}   {'-':>7}   {'-':>7}   "
                        f"{'-':>8}   {'-':>6}   {'-':>6}"
                    )
                    continue

                ins_sub = sorted(r.candles_inside for r in sub)
                bars_sub = sorted(r.bars_watched for r in sub)
                closed_pct = 100.0 * sum(1 for r in sub if r.closed) / len(sub)
                meet_pct = (
                    100.0 * sum(1 for r in sub if r.candles_inside >= MIN_INSIDE_CANDLES)
                    / len(sub)
                )

                med_in = _pct(ins_sub, 50)
                p75_in = _pct(ins_sub, 75)
                mean_in = sum(ins_sub) / len(ins_sub)

                lines.append(
                    f"    {lo:>5.0f}-{hi:<5.0f}  {len(sub):>7}   "
                    f"{med_in:>6.1f}   {mean_in:>7.2f}   "
                    f"{p75_in:>7.1f}   "
                    f"{_pct(bars_sub,50):>8.1f}   "
                    f"{meet_pct:>5.1f}%   "
                    f"{closed_pct:>5.1f}%"
                )

                if best is None or med_in > best[2]:
                    best = (lo, hi, med_in, len(sub), meet_pct)

            # ── Recommended window inside focus ──────────────
            if best:
                lo, hi, med_in, count, meet_pct = best
                lines.append("")
                lines.append(
                    f"  RECOMMENDED for {tf}: "
                    f"{lo:.0f}-{hi:.0f}  "
                    f"(median_inside={med_in:.1f}, "
                    f"pairs_meeting_{MIN_INSIDE_CANDLES}+={meet_pct:.1f}%, "
                    f"n={count})"
                )

            # ── Overall context buckets ──────────────────────
            lines.append("")
            lines.append("  CONTEXT (whole distribution):")
            lines.append(
                "    width_band       pairs   med_in   mean_in   >=MIN%"
            )
            for lo, hi in COARSE_BUCKETS:
                sub = [r for r in rows if lo <= r.width < hi]
                if not sub:
                    continue
                ins_sub = sorted(r.candles_inside for r in sub)
                meet_pct = (
                    100.0 * sum(1 for r in sub if r.candles_inside >= MIN_INSIDE_CANDLES)
                    / len(sub)
                )
                lines.append(
                    f"    {lo:>5.0f}-{hi:<5.0f}  {len(sub):>7}   "
                    f"{_pct(ins_sub,50):>6.1f}   "
                    f"{sum(ins_sub)/len(ins_sub):>7.2f}   "
                    f"{meet_pct:>5.1f}%"
                )

        return "\n".join(lines) + "\n"


# ═══════════════════════════════════════════════════════════════════
# EventBus listener
# ═══════════════════════════════════════════════════════════════════

class ConsoRegressionListener:
    SWING_KINDS = (
        "FirstSwingDetected",
        "SwingHighConfirmed",
        "SwingLowConfirmed",
    )
    CANDLE_KINDS = (
        "CandleClosed", "BarClosed", "NewCandle",
        "ClosedCandle", "OnCandle", "KlineClosed",
    )

    def __init__(self, recorder: ConsoRegressionRecorder | None = None):
        self.recorder = recorder or ConsoRegressionRecorder()
        self._events_seen = 0

    def attach(self, bus) -> None:
        for kind in self.SWING_KINDS:
            bus.subscribe(kind, self._on_swing)
        for kind in self.CANDLE_KINDS:
            try:
                bus.subscribe(kind, self._on_candle)
            except Exception:
                pass

    def _on_swing(self, ev) -> None:
        if ev.tf not in TARGET_TFS:
            return
        p = ev.payload
        index = getattr(p, "index", None)
        price = getattr(p, "price", None)
        swing_type = getattr(p, "swing_type", None)
        if index is None or price is None or swing_type is None:
            return

        st = str(swing_type).lower()
        if "high" in st:
            kind = "swing_high"
        elif "low" in st:
            kind = "swing_low"
        else:
            return

        sw = Swing(index=int(index), unix=int(ev.unix),
                   price=float(price), swing_type=kind)
        self.recorder.on_swing(ev.symbol, ev.tf, sw)
        self._bump()

    def _on_candle(self, ev) -> None:
        if ev.tf not in TARGET_TFS:
            return
        candle = getattr(ev.payload, "candle", None)
        if candle is None:
            candle = ev.payload
        if not all(hasattr(candle, a) for a in ("index", "high", "low", "close")):
            return
        self.recorder.on_candle(ev.symbol, ev.tf, candle)
        self._bump()

    def _bump(self) -> None:
        self._events_seen += 1
        if self._events_seen % 200 == 0:
            self.recorder.flush()


# ═══════════════════════════════════════════════════════════════════
# Math
# ═══════════════════════════════════════════════════════════════════

def _pct(sorted_values: list[float], p: float) -> float:
    if not sorted_values:
        return 0.0
    k = (len(sorted_values) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = k - lo
    return sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac


# ═══════════════════════════════════════════════════════════════════
# Standalone runner
# ═══════════════════════════════════════════════════════════════════

def run() -> None:
    from src.interface.connection import Connection
    from src.interface.marketwatch import MarketWatch
    from src.pipeline.access import bootstrap
    from src.analysis.analysis import Analysis

    symbol = os.getenv("CONSO_SYMBOL", "XAUUSDm")
    months = int(os.getenv("CONSO_MONTHS", "6"))

    conn = Connection()
    conn._startup()
    conn.watch(symbol)
    mw = MarketWatch()

    layer = bootstrap(
        conn, mw,
        symbols=[symbol], months=months,
        depth=DEPTH_BY_TF,
        replay_from_history=True,
        attach_live=False,
    )

    analysis = Analysis(layer)
    listener = ConsoRegressionListener()
    listener.attach(analysis.bus)
    log.info("conso regression listener attached")

    _instrument_replay_candles(analysis, listener)

    log.info("=== catch_up starting (replay only) ===")
    event_count = analysis.catch_up()
    log.info("=== catch_up complete events=%d ===", event_count)

    listener.recorder.finalize_open()
    listener.recorder.flush()
    log.info("wrote regression report to %s", _LOG_PATH)

    try:
        conn.disconnect()
    except Exception:
        pass


def _instrument_replay_candles(analysis, listener: ConsoRegressionListener) -> None:
    original = analysis.on_replay_time

    def wrapped(symbol: str, as_of, tfs: set[str]) -> None:
        for tf in tfs:
            window = analysis.layer.windows.get((symbol, tf))
            if window is None:
                continue
            last = window.last
            if last is None:
                continue
            listener.recorder.on_candle(symbol, tf, last)
        original(symbol, as_of, tfs)

    analysis.on_replay_time = wrapped  # type: ignore[method-assign]


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-7s %(name)s  %(message)s",
    )
    run()