# src/logic/test.py
"""
Live-feed simulation — poll MT5 for closed bars per TF, analyze as ready.

Simulates a production loop:

    while True:
        for tf in TFs:
            closed = fetch closed bars for tf
            if new_bars_since_last_poll:
                for each new closed bar:
                    append to windows[tf]
                    if window has < 3 bars → log WARMUP
                    else                     → analyze
        sleep(1)

The test replays this over the last ~5 hours of history: it preloads
all closed bars, then iterates the merged close-time stream as if
each event were "a poll found this bar". Every WARMUP and every
NEW_NODE/NEW_PAIR is exactly what the live loop would emit.

    python -m src.logic.test

Log: C:\\Users\\user\\Desktop\\Action\\src\\logs\\walkforward_poll.log
"""
from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

LOG_DIR = Path(r"C:\Users\user\Desktop\Action\src\logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "walkforward_poll.log"

fh = logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8")
fh.setFormatter(logging.Formatter(
    "%(asctime)s  %(levelname)-5s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
))
fh.setLevel(logging.DEBUG)

ch = logging.StreamHandler()
ch.setLevel(logging.WARNING)

root = logging.getLogger()
root.setLevel(logging.DEBUG)
root.handlers.clear()
root.addHandler(fh)
root.addHandler(ch)

from src.interface.connection import Connection
from src.logic.fractals import analyze as fractal_analyze
from src.data_structures import Candle


SYMBOL = "XAUUSDm"

# Each TF gets its own lookback. 1m wants a lot of history, 15m only
# needs a handful — and 15m bars only close every 15 min so we can't
# get many in a 5-hour window anyway.
N_BARS_BY_TF = {
    "1m":  3000,
    "5m":   600,
    "15m":  200,
}

TF_MINUTES = {"1m": 1, "5m": 5, "15m": 15}
MIN_BARS_FOR_FRACTAL = 3     # fractal_analyze needs at least 3 bars


# ═══════════════════════════════════════════════════════════════════
# FETCH — what a live poll does per TF
# ═══════════════════════════════════════════════════════════════════
def fetch_closed(symbol: str, tf: str, n: int) -> list:
    """Fetch the last n CLOSED bars for tf (start_pos=1 skips live bar)."""
    import MetaTrader5 as mt5
    tf_const = {
        "1m":  mt5.TIMEFRAME_M1,
        "5m":  mt5.TIMEFRAME_M5,
        "15m": mt5.TIMEFRAME_M15,
    }[tf]
    rates = mt5.copy_rates_from_pos(symbol, tf_const, 1, n)
    if rates is None or len(rates) == 0:
        return []
    fields = set(rates.dtype.names or ())
    vol_field = "tick_volume" if "tick_volume" in fields else "real_volume"
    out = []
    for i, r in enumerate(rates):
        ts = int(r["time"])
        utc = datetime.fromtimestamp(ts, tz=timezone.utc)
        out.append(Candle(
            index=i, open_time=utc, symbol=symbol, timeframe=tf,
            unix_time=ts, utc_time=utc, ny_time=utc,
            open=float(r["open"]), high=float(r["high"]),
            low=float(r["low"]), close=float(r["close"]),
            tick_volume=int(r[vol_field]) if vol_field in fields else 0,
        ))
    return out


def bar_close_unix(bar: Candle) -> int:
    return bar.unix_time + TF_MINUTES[bar.timeframe] * 60


# ═══════════════════════════════════════════════════════════════════
# REPLAY LOOP — same shape as the production poll
# ═══════════════════════════════════════════════════════════════════
def replay(full_by_tf: dict[str, list]) -> dict:
    """
    Walk through time in close-time order, one event per closed bar,
    exactly as the live poll loop would see them.
    """
    log = logging.getLogger("test.walk")

    # Build the merged event stream by CLOSE time
    tf_order = {"1m": 0, "5m": 1, "15m": 2}
    events: list[tuple[int, int, str, Candle]] = []
    for tf, bars in full_by_tf.items():
        for b in bars:
            events.append((bar_close_unix(b), tf_order[tf], tf, b))
    events.sort(key=lambda e: (e[0], e[1]))

    log.info("=== POLL-REPLAY  %d events ===", len(events))

    windows: dict[str, list] = {tf: [] for tf in full_by_tf}
    prev:    dict[str, object] = {tf: None for tf in full_by_tf}
    warmup_milestones: dict[str, list[int]] = {tf: [] for tf in full_by_tf}

    for evt_idx, (close_unix, _prio, tf, bar) in enumerate(events, 1):
        close_dt = datetime.fromtimestamp(close_unix, tz=timezone.utc)
        close_str = close_dt.strftime("%Y-%m-%d %H:%M")

        windows[tf].append(bar)
        n = len(windows[tf])

        # ── WARMUP PHASE — not enough bars for a fractal yet ──
        if n < MIN_BARS_FOR_FRACTAL:
            warmup_milestones[tf].append(n)
            log.info(
                "WARMUP  %s  CLOSE_%-3s  %s  C=%-9.2f  "
                "[%d/%d bars until fractal-ready]",
                close_str, tf.upper(), close_str, bar.close,
                n, MIN_BARS_FOR_FRACTAL,
            )
            continue

        # ── ANALYZABLE PHASE — run the detector ──────────────
        result = fractal_analyze(windows[tf], verbose=False)
        p = prev[tf]
        new_node = new_pair = None
        if p is None:
            if result.nodes: new_node = result.nodes[-1]
            if result.pairs: new_pair = result.pairs[-1]
        else:
            if len(result.nodes) > len(p.nodes): new_node = result.nodes[-1]
            if len(result.pairs) > len(p.pairs): new_pair = result.pairs[-1]

        log.info(
            "EVENT %3d/%d  %s  CLOSE_%-3s  C=%-9.2f  "
            "nodes=%-3d pairs=%-3d",
            evt_idx, len(events), close_str, tf.upper(), bar.close,
            len(result.nodes), len(result.pairs),
        )
        if new_node is not None:
            log.debug(
                "  NEW_NODE [%s] idx=%-3d %s @%.2f compare=%-5s "
                "ref_idx=%s between=%s",
                tf, new_node.index,
                new_node.swing_type.upper(), new_node.price,
                new_node.compare,
                new_node.reference_index, new_node.between_index,
            )
        if new_pair is not None:
            log.debug(
                "  NEW_PAIR [%s] %s->%s dir=%-4s amp=%.2f",
                tf,
                new_pair.start.swing_type.upper(),
                new_pair.end.swing_type.upper(),
                new_pair.direction, new_pair.price_amplitude,
            )

        prev[tf] = result

    # ── summary ──────────────────────────────────────────────
    log.info("=== POLL-REPLAY DONE ===")
    for tf in full_by_tf:
        if prev[tf] is not None:
            log.info("  FINAL %s : %s", tf, prev[tf].summary())
        else:
            log.info(
                "  FINAL %s : NEVER WARMED — only %d bar(s) seen",
                tf, len(windows[tf]),
            )
    return {"events": len(events), "final": prev}


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════
def main() -> int:
    print(f"Logging to: {LOG_FILE}")

    conn = Connection()
    conn._startup()

    print(f"\n=== LIVE-POLL REPLAY ===")
    print(f"    symbol={SYMBOL}  TFs={list(N_BARS_BY_TF)}")
    print(f"    warmup threshold = {MIN_BARS_FOR_FRACTAL} closed bars per TF\n")

    full_by_tf: dict[str, list] = {}
    for tf, n in N_BARS_BY_TF.items():
        bars = fetch_closed(SYMBOL, tf, n)
        if not bars:
            print(f"  [{tf}] no bars — skipping")
            continue
        full_by_tf[tf] = bars
        print(
            f"  [{tf}] {len(bars):>3} closed bars  "
            f"[{bars[0].ny_time:%Y-%m-%d %H:%M} → "
            f"{bars[-1].ny_time:%Y-%m-%d %H:%M}]"
        )

    if not full_by_tf:
        print("no data — exiting")
        conn.disconnect()
        return 1

    stats = replay(full_by_tf)
    print(f"\n=== DONE ===  {stats['events']} events")
    for tf, r in stats["final"].items():
        if r is not None:
            print(f"  final {tf:>3}: {r.summary()}")
        else:
            print(f"  final {tf:>3}: NEVER WARMED")
    print(f"\nLog: {LOG_FILE}")
    conn.disconnect()
    return 0


if __name__ == "__main__":
    sys.exit(main())