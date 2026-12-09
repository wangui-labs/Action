# src/analysis/analysis.py
"""
Analysis — the pipeline driver.

One closed bar of one TF in. One `Interpretation` + one `Decision` out.

Layout (horizontal, one responsibility per section)
───────────────────────────────────────────────────
  1. Imports
  2. Module constants & log routing
  3. Class `Analysis`
       3.1  constructor + per-TF caches
       3.2  window resolver + cache invalidation
       3.3  public entry: on_bar()
       3.4  terminal printers
       3.5  data-path verification + data API
       3.6  pipeline runner
       3.7  SECTION 4   — Fractal
       3.8  SECTION 5   — MSS
       3.9  SECTION 5.2 — Moving average
       3.10 SECTION 5.5 — FVG
       3.11 SECTION 5.6 — Consolidation
       3.12 SECTION 6   — Liquidity      ← live
       3.13 SECTION 7   — Profile/session ← live
       3.14 SECTION 8   — Levels (stub)
       3.15 SECTION 9   — Quads  (stub)
       3.16 SECTION 10  — OTE    (stub)
       3.17 SECTION 10.5 — Targets (stub)
       3.18 SECTION 10.6 — Stop    (stub)
       3.19 SECTION 14 — Interpretation
       3.20 SECTION 15 — Decision
  4. `__all__`

CONTRACT for on_bar()
─────────────────────
  • caller provides ONE closed bar of ONE TF per call
  • caller has already pushed the bar into windows[(symbol, tf)]
  • this method never mutates windows; it reads them

Replay
──────
  `on_bar(..., windows=...)` substitutes a temporary windows dict for
  one call. All caches are cleared, because the as-of window is a
  fresh slice and no cached value can be trusted across calls. The
  liquidity and profile sections call pure functions that obey the
  same rule — they only read `ny_time <= now`.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from src.data_structures.structures import Candle

from src.logic.fractals import analyze as fractal_analyze, FractalResult
from src.logic.consolidation import (
    ConsolidationTracker,
    ConsolidationEvent,
    make_tracker,
)
from src.logic.m_average import measure as ma_measure, MATrendSnapshot
from src.logic.fvg import measure as fvg_measure, FVGSnapshot
from src.logic.mss import measure as mss_measure, MSSResult
from src.logic.liquidity import liquidity_measure, LiquiditySnapshot
from src.logic.profile import SessionProfile, ProfileSnapshot

from src.analysis.structures import (
    FractalOutput, MSSOutput, MAOutput, FVGOutput,
    ConsolidationOutput, LiquidityOutput, ProfileOutput,
    LevelsOutput, QuadOutput, OTEOutput,
    TargetOutput, StopLossOutput,
    Interpretation, Decision, SetupSink,
)


# ═══════════════════════════════════════════════════════════════════
# 2. MODULE CONSTANTS & LOG ROUTING
# ═══════════════════════════════════════════════════════════════════

ALLOWED_TFS = frozenset({"1m", "5m", "15m", "1h", "4h", "D"})
MSS_REFERENCE_TF = "15m"

# Terminal summary logger — on the ROOT logger so it shows even if
# analysis.* sub-loggers are not configured.
terminal = logging.getLogger("ANALYSIS")

SECTION_LOGGERS = {
    "data":      logging.getLogger("analysis.data"),
    "fractal":   logging.getLogger("analysis.fractal"),
    "mss":       logging.getLogger("analysis.mss"),
    "ma":        logging.getLogger("analysis.ma"),
    "fvg":       logging.getLogger("analysis.fvg"),
    "cons":      logging.getLogger("analysis.cons"),
    "liquidity": logging.getLogger("analysis.liquidity"),
    "profile":   logging.getLogger("analysis.profile"),
    "levels":    logging.getLogger("analysis.levels"),
    "quads":     logging.getLogger("analysis.quads"),
    "ote":       logging.getLogger("analysis.ote"),
    "targets":   logging.getLogger("analysis.targets"),
    "stop":      logging.getLogger("analysis.stop"),
    "interp":    logging.getLogger("analysis.interp"),
    "decision":  logging.getLogger("analysis.decision"),
}

log = SECTION_LOGGERS["decision"]


# ═══════════════════════════════════════════════════════════════════
# 3. `Analysis` — the pipeline driver
# ═══════════════════════════════════════════════════════════════════

class Analysis:
    """
    Per-bar pipeline. All sections 4–15 are wired against their logic
    layers; only Levels/Quads/OTE/Targets/Stop are still stubs (kept
    for the pipeline shape).
    """

    # ── which TFs each section reads ─────────────────────────────
    FRACTAL_TFS     = ("1m", "5m", "15m", "1h", "4h", "D")
    MSS_TFS         = (MSS_REFERENCE_TF,)
    MA_TFS          = ("1m", "5m", "15m", "1h", "4h", "D")
    FVG_TFS         = ("1m", "5m", "15m", "1h", "4h", "D")
    CONSOL_TFS      = ("15m", "4h")
    LIQUIDITY_TFS   = ("1m", "5m", "15m", "1h", "4h", "D")
    PROFILE_TFS     = ("1m", "5m", "15m", "1h", "4h", "D")
    LEVELS_TFS      = ("1m", "5m", "15m", "1h", "4h", "D")
    QUAD_TFS        = ("1m", "5m", "15m", "1h", "4h", "D")
    OTE_TFS         = ("1m", "5m", "15m", "1h", "4h", "D")

    # ── per-instrument tunables ──────────────────────────────────
    CONSOL_MIN_SWING_PIPS = {"15m": 60.0, "4h": 80.0}
    CONSOL_MAX_RANGE_PIPS = {"15m": 200.0, "4h": 500.0}

    MIN_BARS_BY_TF = {
        "1m": 300, "5m": 300, "15m": 300,
        "1h": 220, "4h": 120, "D": 60,
    }

    DECIDE_MIN_CONF = 0.59

    # ══════════════════════════════════════════════════════════════
    # 3.1  CONSTRUCTOR
    # ══════════════════════════════════════════════════════════════
    def __init__(self, windows, *, sink=None, pip_size=1.0):
        self.windows = windows
        self.sink = sink
        self.pip_size = pip_size

        self._windows_for_this_bar: Optional[dict] = None

        # stateless logic layer used by section 7
        self._session_profile = SessionProfile()

        # per-TF caches — invalidated when a bar of that TF closes
        self._fractal_cache: dict[tuple[str, str], FractalResult] = {}
        self._ma_cache:      dict[tuple[str, str], MAOutput]     = {}
        self._fvg_cache:     dict[tuple[str, str], FVGOutput]    = {}

        # dedup / change-tracking caches
        self._last_unix:        dict[tuple[str, str], int]   = {}
        self._last_fractal_sig: dict[tuple[str, str], set]   = {}
        self._last_cons_sig:    dict[tuple[str, str], tuple] = {}
        self._last_mss_unix:    dict[tuple[str, str], int]   = {}
        self._last_decision:    dict[tuple[str, str], str]   = {}
        self._count:            dict[tuple[str, str], int]   = {}

        # consolidation state
        self._cons_trackers:   dict[tuple[str, str], ConsolidationTracker] = {}
        self._cons_last_event: dict[tuple[str, str], ConsolidationEvent]   = {}

    # ══════════════════════════════════════════════════════════════
    # 3.2  WINDOW RESOLVER + CACHE INVALIDATION
    # ══════════════════════════════════════════════════════════════
    def _w(self) -> dict:
        return (self._windows_for_this_bar
                if self._windows_for_this_bar is not None
                else self.windows)

    def _invalidate_tf(self, symbol: str, tf: str) -> None:
        key = (symbol, tf)
        self._fractal_cache.pop(key, None)
        self._ma_cache.pop(key, None)
        self._fvg_cache.pop(key, None)

    def _invalidate_all(self) -> None:
        self._fractal_cache.clear()
        self._ma_cache.clear()
        self._fvg_cache.clear()

    # ══════════════════════════════════════════════════════════════
    # 3.3  PUBLIC ENTRY — on_bar()
    # ══════════════════════════════════════════════════════════════
    def on_bar(
        self,
        symbol: str,
        tf: str,
        candle: Candle,
        *,
        windows: Optional[dict] = None,
    ) -> None:
        """
        One closed bar of one TF. Reads windows; never mutates them.

        `windows` (keyword-only): replay harness supplies an "as-of this
        bar" window set. When present, all caches are cleared.
        """
        self._windows_for_this_bar = windows
        if windows is not None:
            self._invalidate_all()
        else:
            self._invalidate_tf(symbol, tf)
        try:
            self._on_bar_inner(symbol, tf, candle)
        finally:
            self._windows_for_this_bar = None

    def _on_bar_inner(self, symbol: str, tf: str, candle: Candle) -> None:
        if tf not in ALLOWED_TFS:
            return

        key = (symbol, tf)

        prev_unix = self._last_unix.get(key)
        if prev_unix is not None and candle.unix_time <= prev_unix:
            log.warning("OUT_OF_ORDER %s %s — dropped", symbol, tf)
            return
        self._last_unix[key] = candle.unix_time
        self._count[key] = self._count.get(key, 0) + 1

        terminal.info(
            "BAR     %-8s %-3s  %s  O=%-9.2f H=%-9.2f L=%-9.2f C=%-9.2f  n=%d",
            symbol, tf,
            candle.ny_time.strftime("%Y-%m-%d %H:%M"),
            candle.open, candle.high, candle.low, candle.close,
            self._count[key],
        )

        if not self._has_minimum_data(symbol):
            SECTION_LOGGERS["data"].debug(
                "WAIT %s — insufficient bars for full pipeline", symbol,
            )
            return

        interpretation = self._run_pipeline(symbol, tf, candle)
        self._print_analysis(symbol, tf, candle, interpretation)

        decision = self._decide(interpretation)
        self._print_decision(symbol, tf, decision)

        prev_dec = self._last_decision.get((symbol, tf))
        if decision.direction != prev_dec and decision.direction != "NEUTRAL":
            SECTION_LOGGERS["decision"].info(
                "DECISION_CHANGE %-8s %-3s  %-5s  conf=%.2f  | %s",
                symbol, tf, decision.direction, decision.confidence,
                decision.reason,
            )
            self._last_decision[(symbol, tf)] = decision.direction

        if decision.is_actionable() and self.sink is not None:
            try:
                self.sink.on_setup(decision)
            except Exception:
                log.exception("sink failed for %s", decision)

    # ══════════════════════════════════════════════════════════════
    # 3.4  TERMINAL PRINTERS
    # ══════════════════════════════════════════════════════════════
    def _print_analysis(self, symbol: str, tf: str, candle: Candle,
                        interp: Interpretation) -> None:
        ma   = interp.ma
        fvg  = interp.fvg
        mss  = interp.mss
        fr   = interp.fractal
        cons = interp.cons
        liq  = interp.liquidity
        prof = interp.profile

        tf_order = ("1m", "5m", "15m", "1h", "4h", "D")
        per_tf = " ".join(
            f"{t}:{'+' if ma.per_tf_direction.get(t, 0) > 0 else '-' if ma.per_tf_direction.get(t, 0) < 0 else '.'}"
            for t in tf_order
        )

        na = fvg.nearest_above
        nb = fvg.nearest_below
        na_str = f"{na.bottom:.2f}..{na.top:.2f}({na.tf})" if na else "—"
        nb_str = f"{nb.bottom:.2f}..{nb.top:.2f}({nb.tf})" if nb else "—"

        if mss.detected:
            trig_kind = "LL" if mss.direction == "bullish" else "HH"
            brk_kind  = "high" if mss.direction == "bullish" else "low"
            age_min   = mss.minutes_since_break
            age_str = ("—" if age_min < 0
                       else (f"{age_min:.0f}min ago" if age_min < 60
                             else f"{age_min / 60:.0f}h ago"))
            mss_str = (
                f"{mss.direction.upper():<7}  "
                f"{trig_kind}@{mss.trigger_price:.2f} → "
                f"broke {brk_kind} {mss.broken_swing_price:.2f}  "
                f"({mss.break_distance_atr:+.2f}×ATR, {age_str})"
            )
        else:
            lh = f"{mss.last_high_price:.2f}" if mss.last_high_price else "—"
            ll = f"{mss.last_low_price:.2f}"  if mss.last_low_price  else "—"
            mss_str = f"none (lastH={lh} lastL={ll})"

        if cons.active_range is not None:
            ar = cons.active_range
            cons_str = (
                f"[{ar.range_low:.2f}..{ar.range_high:.2f}] "
                f"{ar.range_pips:.0f}p {ar.state} "
                f"inside={ar.candles_inside} wicks={ar.wick_out_count} "
                f"pos={ar.position:.2f}({ar.zone})"
            )
            if cons.just_formed:
                cons_str += "  ★ JUST FORMED"
            if cons.just_exited:
                cons_str += "  ⚡ JUST EXITED"
        elif tf in self.CONSOL_TFS:
            cons_str = "—"
        else:
            cons_str = f"(not tracked on {tf})"

        terminal.info(
            "ANALYSIS %-8s %-3s  close=%.2f\n"
            "   MA    : %-7s  conf=%3.0f%%  band=%-11s  S=%+.2f  B=%.2f/%.2f  align=%s\n"
            "           per-TF  %s\n"
            "   FVG   : open=%d  above=%d  below=%d  straddle=%d  | near↑ %s  near↓ %s\n"
            "   MSS   : %s\n"
            "   CONS  : %s\n"
            "   FRACT : nodes=%d  pairs=%d  valid=%d",
            symbol, tf, candle.close,
            ma.direction, ma.confidence * 100, ma.band,
            ma.weighted_score, ma.bull_score, ma.bear_score,
            ma.higher_tf_alignment, per_tf,
            fvg.count_open, len(fvg.above), len(fvg.below), len(fvg.straddling),
            na_str, nb_str, mss_str, cons_str,
            len(fr.nodes), len(fr.pairs), len(fr.valid_extremes),
        )

        self._print_profile_and_liquidity(symbol, prof, liq)

    def _print_profile_and_liquidity(
        self, symbol: str, prof: ProfileOutput, liq: LiquidityOutput,
    ) -> None:
        # Session line
        sess_bits = (
            f"day={prof.trading_day_name or '—'}  "
            f"state={prof.market_state or '—'}  "
            f"session={prof.current_session or '—'}  "
            f"dayFrac={prof.day_elapsed_fraction:.2f}"
        )
        if prof.in_killzone and prof.current_killzone:
            sess_bits += f"  KZ={prof.current_killzone}"
        terminal.info("   SESSN : %s", sess_bits)

        # Liquidity context line
        def _lp(p, tag=""):
            return f"{tag}{p.price:.2f}({p.source})" if p else f"{tag}—"

        ctx = (
            f"pos={liq.range_position:.2f}  "
            f"H={liq.today_high:.2f}  L={liq.today_low:.2f}  "
            f"short↓={_lp(liq.short_term_below)}  "
            f"short↑={_lp(liq.short_term_above)}"
        )
        terminal.info("   LIQ   : %s", ctx)

        # Equal-H/L + horizon summary
        eq_bits = ""
        if liq.equal_highs_near:
            eq_bits += f" eqH@{liq.equal_highs_near.price:.2f}"
        if liq.equal_lows_near:
            eq_bits += f" eqL@{liq.equal_lows_near.price:.2f}"
        med_a = ", ".join(f"{p.price:.2f}" for p in liq.medium_term_above) or "—"
        med_b = ", ".join(f"{p.price:.2f}" for p in liq.medium_term_below) or "—"
        long_a = ", ".join(f"{p.price:.2f}" for p in liq.long_term_above) or "—"
        long_b = ", ".join(f"{p.price:.2f}" for p in liq.long_term_below) or "—"
        terminal.info(
            "           med↑[%s]  med↓[%s]  long↑[%s]  long↓[%s]%s  "
            "open=%d takenToday=%d",
            med_a, med_b, long_a, long_b, eq_bits,
            sum(1 for p in liq.pools if p.state == "OPEN"),
            len(liq.taken_today),
        )

    def _print_decision(self, symbol: str, tf: str,
                        decision: Decision) -> None:
        terminal.info(
            "DECIDE  %-8s %-3s  %-5s  conf=%3.0f%%  | %s",
            symbol, tf, decision.direction,
            decision.confidence * 100,
            decision.reason,
        )

    # ══════════════════════════════════════════════════════════════
    # 3.5  DATA-PATH VERIFICATION + DATA API
    # ══════════════════════════════════════════════════════════════
    def verify_data_path(self, symbol: str) -> dict:
        report = {"symbol": symbol, "tfs": {}, "ok": True}
        for tf in self.FRACTAL_TFS:
            w = self._w().get((symbol, tf))
            if w is None:
                report["tfs"][tf] = {"status": "missing"}
                report["ok"] = False
                continue
            bars = w.bars()
            ordered = all(
                bars[i].unix_time < bars[i + 1].unix_time
                for i in range(len(bars) - 1)
            )
            report["tfs"][tf] = {
                "bars": len(bars),
                "ordered": ordered,
                "last_unix": bars[-1].unix_time if bars else 0,
                "last_tf": bars[-1].timeframe if bars else "",
            }
            if not ordered or (bars and bars[-1].timeframe != tf):
                report["ok"] = False
        return report

    def bars_for(self, symbol: str, tf: str) -> list[Candle]:
        w = self._w().get((symbol, tf))
        return w.bars() if w is not None else []

    def bars_for_multi(self, symbol: str, tfs: tuple[str, ...],
                       ) -> dict[str, list[Candle]]:
        return {tf: self.bars_for(symbol, tf) for tf in tfs}

    def latest(self, symbol: str, tf: str) -> Optional[Candle]:
        bars = self.bars_for(symbol, tf)
        return bars[-1] if bars else None

    def _has_minimum_data(self, symbol: str) -> bool:
        return all(
            len(self.bars_for(symbol, tf)) >= self.MIN_BARS_BY_TF.get(tf, 300)
            for tf in self.FRACTAL_TFS
        )

    # ══════════════════════════════════════════════════════════════
    # 3.6  PIPELINE RUNNER
    # ══════════════════════════════════════════════════════════════
    def _run_pipeline(self, symbol: str, tf: str,
                      candle: Candle) -> Interpretation:
        fractal_out  = self._section_fractal(symbol)
        mss_out      = self._section_mss(symbol, fractal_out)
        ma_out       = self._section_ma(symbol)
        fvg_out      = self._section_fvg(symbol)
        cons_out     = self._section_consolidation(symbol, tf, candle, fractal_out)
        liq_out      = self._section_liquidity(symbol, fractal_out)
        profile_out  = self._section_profile(symbol)
        levels_out   = self._section_levels(symbol, fractal_out)
        quads_out    = self._section_quads(symbol, levels_out)
        ote_out      = self._section_ote(symbol, fractal_out, fvg_out)
        targets_out  = self._section_targets(symbol, fractal_out, liq_out, levels_out)
        stop_out     = self._section_stop_loss(symbol, fractal_out, liq_out)

        return self._interpret(
            symbol=symbol, tf=tf, candle=candle,
            fractal=fractal_out, mss=mss_out, ma=ma_out,
            fvg=fvg_out, cons=cons_out, liquidity=liq_out,
            profile=profile_out, levels=levels_out, quads=quads_out,
            ote=ote_out, targets=targets_out, stop=stop_out,
        )

    # ══════════════════════════════════════════════════════════════
    # 3.7  SECTION 4 — FRACTAL
    # ══════════════════════════════════════════════════════════════
    def _section_fractal(self, symbol: str) -> FractalOutput:
        agg_nodes: list = []
        agg_pairs: list = []
        agg_valid: list = []

        for tf in self.FRACTAL_TFS:
            key = (symbol, tf)
            result = self._fractal_cache.get(key)
            if result is None:
                bars = self.bars_for(symbol, tf)
                if len(bars) < 3:
                    continue
                result = fractal_analyze(bars, verbose=False)
                self._fractal_cache[key] = result
            agg_nodes.extend(result.nodes)
            agg_pairs.extend(result.pairs)
            agg_valid.extend(result.valid_extremes)
            self._log_confirmed(symbol, tf, result)

        return FractalOutput(
            nodes=agg_nodes, pairs=agg_pairs, valid_extremes=agg_valid,
            summary=f"nodes={len(agg_nodes)} valid={len(agg_valid)}",
        )

    def _log_confirmed(self, symbol: str, tf: str,
                       result: FractalResult) -> None:
        key = (symbol, tf)
        seen = self._last_fractal_sig.setdefault(key, set())
        for n in result.valid_extremes:
            sig = (n.index, n.swing_type, n.compare)
            if sig in seen:
                continue
            seen.add(sig)
            SECTION_LOGGERS["fractal"].info(
                "CONFIRMED %-8s %-3s  %-2s %-4s @%.2f  idx=%-4d  ref=%-3s  between=%s",
                symbol, tf, n.compare,
                n.swing_type.replace("swing_", "").upper(),
                n.price, n.index, n.reference_index, n.between_index,
            )

    # ══════════════════════════════════════════════════════════════
    # 3.8  SECTION 5 — MSS
    # ══════════════════════════════════════════════════════════════
    def _section_mss(self, symbol: str,
                     fractal: FractalOutput) -> MSSOutput:
        bars = self.bars_for(symbol, MSS_REFERENCE_TF)
        if len(bars) < 3:
            return MSSOutput(reason="no 15m bars")

        key = (symbol, MSS_REFERENCE_TF)
        fr = self._fractal_cache.get(key)
        if fr is None:
            fr = fractal_analyze(bars, verbose=False)
            self._fractal_cache[key] = fr

        return self._mss_output_from_result(mss_measure(bars, fr, verbose=False))

    @staticmethod
    def _mss_output_from_result(res: Optional[MSSResult]) -> MSSOutput:
        """Local converter — MSSOutput lives in structures.py, not mss.py."""
        if res is None:
            return MSSOutput(reason="no bars")
        lh = res.last_high.price if res.last_high else None
        ll = res.last_low.price if res.last_low else None

        if not res.detected or res.latest is None:
            return MSSOutput(
                last_high_price=lh, last_low_price=ll,
                reason="no confirmed 4-step MSS in window",
            )

        s = res.latest
        trig, ref, brk = s.trigger_node, s.reference_node, s.broken_node
        trig_kind = "LL" if s.direction == "bullish" else "HH"
        brk_kind  = brk.swing_type.replace("swing_", "")
        age_min   = res.minutes_since_break
        age_str = ("—" if age_min < 0
                   else (f"{age_min:.0f}min ago" if age_min < 60
                         else f"{age_min / 60:.0f}h ago"))
        return MSSOutput(
            detected=True,
            direction=s.direction,
            trigger_price=trig.price, trigger_index=trig.index,
            broken_swing_index=brk.index, broken_swing_price=brk.price,
            reference_price=ref.price, reference_index=ref.index,
            break_candle_index=s.break_index,
            break_close=s.break_close,
            break_distance_atr=s.break_distance_atr,
            minutes_since_break=age_min,
            last_high_price=lh, last_low_price=ll,
            reason=(
                f"{trig_kind}@{trig.price:.2f} "
                f"→ broke {brk_kind}@{brk.price:.2f} "
                f"(close {s.break_close:.2f}, "
                f"{s.break_distance_atr:+.2f}×ATR, {age_str})"
            ),
        )

    # ══════════════════════════════════════════════════════════════
    # 3.9  SECTION 5.2 — MOVING AVERAGE
    # ══════════════════════════════════════════════════════════════
    def _section_ma(self, symbol: str) -> MAOutput:
        snap = ma_measure(self._w(), symbol)
        return self._ma_output_from_snapshot(snap)

    @staticmethod
    def _ma_output_from_snapshot(snap: Optional[MATrendSnapshot]) -> MAOutput:
        if snap is None:
            return MAOutput(reason="no data")
        htf, ltf = snap.higher_tf_direction, snap.lower_tf_direction
        align = "unknown" if (htf == 0 or ltf == 0) else (
            "aligned" if htf == ltf else "conflict"
        )
        return MAOutput(
            direction=snap.direction,
            confidence=snap.confidence,
            bull_score=snap.bull_score,
            bear_score=snap.bear_score,
            weighted_score=snap.weighted_score,
            band=snap.band,
            per_tf_direction={tf: s.direction for tf, s in snap.per_tf.items()},
            higher_tf_alignment=align,
            reason=snap.reason,
        )

    # ══════════════════════════════════════════════════════════════
    # 3.10 SECTION 5.5 — FVG
    # ══════════════════════════════════════════════════════════════
    def _section_fvg(self, symbol: str) -> FVGOutput:
        snap = fvg_measure(self._w(), symbol)
        return self._fvg_output_from_snapshot(snap)

    @staticmethod
    def _fvg_output_from_snapshot(snap: Optional[FVGSnapshot]) -> FVGOutput:
        if snap is None:
            return FVGOutput()
        return FVGOutput(
            above=snap.above, below=snap.below, straddling=snap.straddling,
            nearest_above=snap.nearest_above, nearest_below=snap.nearest_below,
            count_open=snap.count_open, current_price=snap.current_price,
        )

    def _fvg_for_tf(self, symbol: str, tf: str) -> Optional[FVGOutput]:
        return self._fvg_cache.get((symbol, tf))

    # ══════════════════════════════════════════════════════════════
    # 3.11 SECTION 5.6 — CONSOLIDATION
    # ══════════════════════════════════════════════════════════════
    def _get_cons_tracker(self, symbol: str, tf: str) -> ConsolidationTracker:
        key = (symbol, tf)
        if key not in self._cons_trackers:
            self._cons_trackers[key] = make_tracker(
                symbol=symbol, tf=tf, pip_size=self.pip_size,
                min_swing_pips=self.CONSOL_MIN_SWING_PIPS.get(tf, 60.0),
            )
        return self._cons_trackers[key]

    def _section_consolidation(
        self, symbol: str, tf: str, candle: Candle, fractal: FractalOutput,
    ) -> ConsolidationOutput:
        if tf not in self.CONSOL_TFS:
            return ConsolidationOutput()

        per_tf_result = self._fractal_cache.get((symbol, tf))
        if per_tf_result is None:
            bars = self.bars_for(symbol, tf)
            if len(bars) < 3:
                return ConsolidationOutput()
            per_tf_result = fractal_analyze(bars, verbose=False)
            self._fractal_cache[(symbol, tf)] = per_tf_result

        tracker = self._get_cons_tracker(symbol, tf)
        events = tracker.on_bar(candle, per_tf_result.pairs)

        if events:
            self._cons_last_event[(symbol, tf)] = events[-1]
        else:
            self._cons_last_event.pop((symbol, tf), None)

        for evt in events:
            SECTION_LOGGERS["cons"].info(
                "CONSOL %-8s %-3s  %s%s",
                symbol, tf, evt.kind.upper(), evt.record.describe_debug(),
            )

        return ConsolidationOutput(
            tracker=tracker,
            active_range=tracker.active_range,
            is_ranging=tracker.is_ranging,
            last_event=self._cons_last_event.get((symbol, tf)),
        )

    # ══════════════════════════════════════════════════════════════
    # 3.12 SECTION 6 — LIQUIDITY   ← live
    # ══════════════════════════════════════════════════════════════
    def _section_liquidity(self, symbol: str,
                           fractal: FractalOutput) -> LiquidityOutput:
        candle = self.latest(symbol, "1m")
        if candle is None:
            return LiquidityOutput()
        snap = liquidity_measure(
            self._w(), symbol, candle.ny_time, pip_size=self.pip_size,
        )
        out = LiquidityOutput.from_snapshot(snap)
        SECTION_LOGGERS["liquidity"].debug(
            "LIQ %-8s  price=%.2f  range=%.2f  "
            "short↑=%s short↓=%s  eqH=%s eqL=%s  open=%d taken=%d",
            symbol, snap.price, snap.range_position,
            f"{snap.short_term_above.price:.2f}" if snap.short_term_above else "—",
            f"{snap.short_term_below.price:.2f}" if snap.short_term_below else "—",
            f"{snap.equal_highs_near.price:.2f}" if snap.equal_highs_near else "—",
            f"{snap.equal_lows_near.price:.2f}"  if snap.equal_lows_near  else "—",
            sum(1 for p in snap.pools if p.state == "OPEN"),
            len(snap.taken_today),
        )
        return out

    # ══════════════════════════════════════════════════════════════
    # 3.13 SECTION 7 — PROFILE / SESSION   ← live (time-only)
    # ══════════════════════════════════════════════════════════════
    def _section_profile(self, symbol: str) -> ProfileOutput:
        candle = self.latest(symbol, "1m")
        if candle is None:
            return ProfileOutput()
        snap: ProfileSnapshot = self._session_profile.at(candle.ny_time)
        out = ProfileOutput.from_snapshot(snap)
        SECTION_LOGGERS["profile"].debug(
            "PROFILE %-8s  %s  day=%s  state=%s  session=%s  kz=%s",
            symbol, snap.ny_time.strftime("%Y-%m-%d %H:%M"),
            snap.trading_day_name, snap.market_state.value,
            snap.current_session or "—", snap.current_killzone.value,
        )
        return out

    # ══════════════════════════════════════════════════════════════
    # 3.14 SECTION 8 — LEVELS (stub)
    # ══════════════════════════════════════════════════════════════
    def _section_levels(self, symbol: str,
                        fractal: FractalOutput) -> LevelsOutput:
        return LevelsOutput()

    # ══════════════════════════════════════════════════════════════
    # 3.15 SECTION 9 — QUADS (stub)
    # ══════════════════════════════════════════════════════════════
    def _section_quads(self, symbol: str,
                       levels: LevelsOutput) -> QuadOutput:
        return QuadOutput()

    # ══════════════════════════════════════════════════════════════
    # 3.16 SECTION 10 — OTE (stub)
    # ══════════════════════════════════════════════════════════════
    def _section_ote(self, symbol: str,
                     fractal: FractalOutput,
                     fvg: FVGOutput) -> OTEOutput:
        return OTEOutput()

    # ══════════════════════════════════════════════════════════════
    # 3.17 SECTION 10.5 — TARGETS (stub)
    # ══════════════════════════════════════════════════════════════
    def _section_targets(self, symbol: str,
                         fractal: FractalOutput,
                         liquidity: LiquidityOutput,
                         levels: LevelsOutput) -> TargetOutput:
        return TargetOutput()

    # ══════════════════════════════════════════════════════════════
    # 3.18 SECTION 10.6 — STOP LOSS (stub)
    # ══════════════════════════════════════════════════════════════
    def _section_stop_loss(self, symbol: str,
                           fractal: FractalOutput,
                           liquidity: LiquidityOutput) -> StopLossOutput:
        return StopLossOutput()

    # ══════════════════════════════════════════════════════════════
    # 3.19 SECTION 14 — INTERPRETATION
    # ══════════════════════════════════════════════════════════════
    def _interpret(
        self, *, symbol: str, tf: str, candle: Candle,
        fractal: FractalOutput, mss: MSSOutput, ma: MAOutput,
        fvg: FVGOutput, cons: ConsolidationOutput,
        liquidity: LiquidityOutput, profile: ProfileOutput,
        levels: LevelsOutput, quads: QuadOutput, ote: OTEOutput,
        targets: TargetOutput, stop: StopLossOutput,
    ) -> Interpretation:
        cons_bit = ""
        if cons.active_range is not None:
            cons_bit = (
                f"  cons=[{cons.active_range.range_low:.2f}.."
                f"{cons.active_range.range_high:.2f}]"
                f"({cons.active_range.state})"
            )
        summary = (
            f"{ma.direction} {ma.confidence:.0%}  "
            f"(S={ma.weighted_score:+.2f} band={ma.band})  "
            f"fvg(open={fvg.count_open} above={len(fvg.above)} below={len(fvg.below)})  "
            f"mss({'yes ' + mss.direction if mss.detected else 'no'})"
            f"{cons_bit}"
        )
        SECTION_LOGGERS["interp"].debug(
            "INTERP %-8s %-3s  %s", symbol, tf, summary,
        )
        return Interpretation(
            symbol=symbol, tf=tf, as_of_unix=candle.unix_time,
            fractal=fractal, mss=mss, ma=ma, fvg=fvg, cons=cons,
            liquidity=liquidity, profile=profile, levels=levels,
            quads=quads, ote=ote, targets=targets, stop=stop,
            summary=summary,
        )

    # ══════════════════════════════════════════════════════════════
    # 3.20 SECTION 15 — DECISION
    # ══════════════════════════════════════════════════════════════
    def _decide(self, interp: Interpretation) -> Decision:
        ma = interp.ma
        side = {"bullish": "BUY", "bearish": "SELL"}.get(ma.direction)

        if side is None or ma.confidence < self.DECIDE_MIN_CONF:
            return Decision(
                symbol=interp.symbol, tf=interp.tf,
                as_of_unix=interp.as_of_unix,
                direction="NEUTRAL", confidence=0.0,
                reason=(
                    f"{ma.direction} {ma.confidence:.0%} "
                    f"— below gate ({self.DECIDE_MIN_CONF:.0%})"
                ),
                interpretation=interp,
            )

        return Decision(
            symbol=interp.symbol, tf=interp.tf,
            as_of_unix=interp.as_of_unix,
            direction=side, confidence=ma.confidence,
            reason=f"{ma.direction} {ma.confidence:.0%}  ({ma.band})",
            interpretation=interp,
        )


# ═══════════════════════════════════════════════════════════════════
# 4. EXPORTS
# ═══════════════════════════════════════════════════════════════════

__all__ = [
    "Analysis",
    "ALLOWED_TFS", "MSS_REFERENCE_TF",
    "SECTION_LOGGERS", "terminal", "log",
    # Re-export the output types so downstream imports keep working
    "FractalOutput", "MSSOutput", "MAOutput", "FVGOutput",
    "ConsolidationOutput", "LiquidityOutput", "ProfileOutput",
    "LevelsOutput", "QuadOutput", "OTEOutput",
    "TargetOutput", "StopLossOutput",
    "Interpretation", "Decision", "SetupSink",
]