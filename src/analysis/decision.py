# src/analysis/decision.py
"""
Decision — turn observations into a complete, executable trade ticket.

The analysis layer produces observations (swings, legs, MSS, zones).
This module reads those observations and produces ONE TradePlan — a
complete trade ticket with:

    • identity         plan_id, created_unix — for audit + freshness
    • the ACTION       (BUY / SELL / WAIT)
    • the CONVICTION   (why — drivers, score, supporting detail)
    • the MARKET       (current bid / ask)
    • the ENTRY        (price, type, OTE zone, projected OTE levels)
    • the STOP         (level + basis)
    • the TARGETS      (T1, T2, T3 — each with the swing it's from)
    • the OBJECTIVES   (short-term vs long-term)
    • the MATH         (lot size, risk/reward, $ risk, $ reward)
    • the LIFECYCLE    (validity window, timestamps, TF, observations)

The plan is the order. When the operator approves in human_gate, the
runner sends the plan straight to the order interface — buy_market or
sell_market, with stop_loss and take_profit from the plan.

WAIT is a valid plan — "no trade today." The engine ALWAYS returns a
TradePlan — the operator always gets an answer.

THE API:
    from src.analysis.decision import DecisionEngine, TradePlan
    engine = DecisionEngine(risk_budget=20.0, min_rr=1.5)
    plan = engine.decide(events=..., layer=..., symbol="XAUUSDm",
                         acc=acc, now_unix=int(time.time()))
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# TRADE PLAN — the complete executable ticket
# ═══════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class TradePlan:
    """A complete, executable trade ticket. WAIT is a valid plan."""
    # ── identity (NEW — for human_gate traceability + freshness) ──
    plan_id: str = ""                  # "mss-<tf>-<confirm_unix>-<direction>"
    created_unix: int = 0              # when the plan was created (wall clock)

    # ── identity ────────────────────────────────────────────
    symbol: str = ""
    side: str = "WAIT"                 # "BUY" | "SELL" | "WAIT"
    reason: str = ""

    # ── market snapshot ─────────────────────────────────────
    current_bid: Optional[float] = None
    current_ask: Optional[float] = None

    # ── why — conviction ────────────────────────────────────
    drivers: tuple[str, ...] = ()
    conviction: str = "none"           # "high" | "medium" | "low" | "none"
    conviction_score: int = 0          # 0–100
    supporting: dict = field(default_factory=dict)

    # ── entry ───────────────────────────────────────────────
    entry_price: Optional[float] = None
    entry_type: Optional[str] = None
    entry_zone_low: Optional[float] = None
    entry_zone_high: Optional[float] = None
    ote_projected: tuple[float, ...] = ()
    in_ote_now: bool = False

    # ── stop ────────────────────────────────────────────────
    stop_loss: Optional[float] = None
    stop_basis: Optional[str] = None

    # ── targets ─────────────────────────────────────────────
    take_profit: tuple[float, ...] = ()
    target_basis: tuple[str, ...] = ()
    objectives: str = ""

    # ── trade math ──────────────────────────────────────────
    lot_size: Optional[float] = None
    risk_reward: Optional[float] = None
    risk_dollars: Optional[float] = None
    reward_dollars: Optional[float] = None

    # ── lifecycle ───────────────────────────────────────────
    valid_until_unix: Optional[int] = None
    decided_unix: int = 0
    decided_tf: str = ""
    observations_used: tuple[str, ...] = ()

    # ── introspection ───────────────────────────────────────
    def is_wait(self) -> bool:
        return self.side == "WAIT"

    def is_actionable(self) -> bool:
        return (
            self.side in ("BUY", "SELL")
            and self.entry_price is not None
            and self.stop_loss is not None
            and len(self.take_profit) > 0
        )

    def is_expired(self, now_unix: int) -> bool:
        if self.valid_until_unix is None:
            return False
        return now_unix > self.valid_until_unix

    def age_seconds(self, now_unix: int) -> Optional[float]:
        """Seconds since creation — None if no created_unix."""
        if not self.created_unix:
            return None
        return max(0.0, now_unix - self.created_unix)

    def to_dict(self) -> dict:
        return {
            "plan_id": self.plan_id,
            "created_unix": self.created_unix,
            "symbol": self.symbol, "side": self.side, "reason": self.reason,
            "current_bid": self.current_bid, "current_ask": self.current_ask,
            "drivers": list(self.drivers),
            "conviction": self.conviction,
            "conviction_score": self.conviction_score,
            "supporting": self.supporting,
            "entry_price": self.entry_price, "entry_type": self.entry_type,
            "entry_zone_low": self.entry_zone_low,
            "entry_zone_high": self.entry_zone_high,
            "ote_projected": list(self.ote_projected),
            "in_ote_now": self.in_ote_now,
            "stop_loss": self.stop_loss, "stop_basis": self.stop_basis,
            "take_profit": list(self.take_profit),
            "target_basis": list(self.target_basis),
            "objectives": self.objectives,
            "lot_size": self.lot_size,
            "risk_reward": round(self.risk_reward, 3) if self.risk_reward is not None else None,
            "risk_dollars": self.risk_dollars,
            "reward_dollars": self.reward_dollars,
            "valid_until_unix": self.valid_until_unix,
            "decided_unix": self.decided_unix,
            "decided_tf": self.decided_tf,
            "observations_used": list(self.observations_used),
        }


# ═══════════════════════════════════════════════════════════════════
# DECISION ENGINE
# ═══════════════════════════════════════════════════════════════════

class DecisionEngine:
    """Reads observations → produces one TradePlan. Stateless."""

    def __init__(
        self,
        *,
        risk_budget: float = 20.0,
        min_rr: float = 1.5,
        stop_buffer_atr: float = 0.2,
        target_count: int = 3,
        valid_for_bars: int = 10,
        target_min_atr: float = 0.2,
        ote_low: float = 0.618,
        ote_high: float = 0.786,
    ):
        if risk_budget <= 0:
            raise ValueError("risk_budget must be > 0")
        if min_rr <= 0:
            raise ValueError("min_rr must be > 0")
        if target_count < 1:
            raise ValueError("target_count must be >= 1")
        self.risk_budget = float(risk_budget)
        self.min_rr = float(min_rr)
        self.stop_buffer_atr = float(stop_buffer_atr)
        self.target_count = int(target_count)
        self.valid_for_bars = int(valid_for_bars)
        self.target_min_atr = float(target_min_atr)
        self.ote_low = float(ote_low)
        self.ote_high = float(ote_high)

    # ══════════════════════════════════════════════════════════
    # PUBLIC
    # ══════════════════════════════════════════════════════════
    def decide(self, *, events, layer, symbol: str, acc,
               now_unix: int) -> TradePlan:
        """Build a complete TradePlan from the current observations."""

        # ── 1. find the signal ──────────────────────────────
        mss = self._find_last_confirmed_mss(events)
        if mss is None:
            return self._wait(
                symbol, now_unix,
                reason="no confirmed MSS in observations",
            )

        # ── 2. plan identity — deterministic from the signal ─
        plan_id = f"mss-{mss.tf}-{mss.confirm_unix}-{mss.direction}"
        created_unix = int(now_unix)

        side = "BUY" if mss.direction == "bullish" else "SELL"

        # ── 3. market snapshot ──────────────────────────────
        bid = getattr(acc, "bid", None)
        ask = getattr(acc, "ask", None)
        if bid is None or ask is None:
            return self._wait(
                symbol, now_unix,
                reason="no current price (MT5 disconnected?)",
                decided_tf=mss.tf,
                plan_id=plan_id, created_unix=created_unix,
            )
        bid = float(bid)
        ask = float(ask)
        entry = ask if side == "BUY" else bid

        # ── 4. ATR for buffers ──────────────────────────────
        atr = self._atr_for_tf(layer, symbol, mss.tf)
        if atr <= 0:
            return self._wait(
                symbol, now_unix,
                reason="ATR unavailable — cannot size buffer",
                decided_tf=mss.tf,
                plan_id=plan_id, created_unix=created_unix,
            )

        # ── 5. stop — sweep ± buffer ────────────────────────
        buffer = self.stop_buffer_atr * atr
        if side == "BUY":
            stop = float(mss.trigger_price) - buffer
            stop_side = "below"
        else:
            stop = float(mss.trigger_price) + buffer
            stop_side = "above"
        stop_basis = (
            f"MSS trigger sweep @ {mss.trigger_price:.2f} "
            f"{stop_side} − {buffer:.2f} (0.2 × ATR {atr:.2f})"
        )

        # ── 6. targets — structure + basis ──────────────────
        targets, target_basis = self._targets_from_structure(
            layer=layer, symbol=symbol, mss=mss,
            n=self.target_count, atr=atr,
        )
        if not targets:
            return self._wait(
                symbol, now_unix,
                reason="no swing structure beyond confirm — no target",
                decided_tf=mss.tf,
                plan_id=plan_id, created_unix=created_unix,
            )

        # ── 7. risk / reward ────────────────────────────────
        if side == "BUY":
            risk = entry - stop
            reward = targets[0] - entry
        else:
            risk = stop - entry
            reward = entry - targets[0]
        if risk <= 0:
            return self._wait(
                symbol, now_unix,
                reason=f"invalid risk ({risk:.2f}) — stop on wrong side",
                decided_tf=mss.tf,
                plan_id=plan_id, created_unix=created_unix,
            )
        rr = reward / risk
        if rr < self.min_rr:
            return self._wait(
                symbol, now_unix,
                reason=f"RR too low ({rr:.2f} < {self.min_rr})",
                decided_tf=mss.tf,
                plan_id=plan_id, created_unix=created_unix,
            )

        # ── 8. OTE — the retracement band ───────────────────
        leg_a, leg_b = self._leg_extremes_for_mss(layer, symbol, mss)
        entry_zone_low = entry_zone_high = None
        ote_projected: tuple[float, ...] = ()
        in_ote_now = False
        if leg_a is not None and leg_b is not None:
            ote_levels = self._project_ote(leg_a, leg_b, side)
            ote_projected = tuple(ote_levels)
            entry_zone_low, entry_zone_high = sorted(ote_levels)
            in_ote_now = entry_zone_low <= entry <= entry_zone_high

        # ── 9. drivers + conviction ─────────────────────────
        drivers, supporting, score = self._build_drivers(
            events=events, layer=layer, symbol=symbol,
            mss=mss, side=side, entry=entry,
            entry_zone=(entry_zone_low, entry_zone_high),
            in_ote_now=in_ote_now,
        )
        conviction = self._score_to_conviction(score)

        # ── 10. lifecycle ───────────────────────────────────
        from src.pipeline.settings import TF_MINUTES
        bar_seconds = TF_MINUTES.get(mss.tf, 60) * 60
        valid_until = int(now_unix) + self.valid_for_bars * bar_seconds

        # ── 11. position size + $ amounts ───────────────────
        lot_size = self._compute_lot_size(
            symbol=symbol, risk_dollars=self.risk_budget, risk_price=risk,
        )
        risk_dollars = self.risk_budget if lot_size else None
        reward_dollars = round(self.risk_budget * rr, 2) if lot_size else None

        # ── 12. objectives ──────────────────────────────────
        objectives = (
            f"Short-term: {', '.join(f'{t:.2f}' for t in targets[:3])} "
            f"(nearest structure on {mss.tf}); "
            f"Long-term: hold to T1 first, trail to higher-TF swings"
        )

        # ── 13. build the plan ──────────────────────────────
        return TradePlan(
            plan_id=plan_id,
            created_unix=created_unix,
            symbol=symbol, side=side,
            reason=f"{mss.direction} MSS confirmed on {mss.tf}",
            current_bid=bid, current_ask=ask,
            drivers=drivers,
            conviction=conviction,
            conviction_score=score,
            supporting=supporting,
            entry_price=entry, entry_type="market",
            entry_zone_low=entry_zone_low,
            entry_zone_high=entry_zone_high,
            ote_projected=ote_projected,
            in_ote_now=in_ote_now,
            stop_loss=stop, stop_basis=stop_basis,
            take_profit=tuple(targets),
            target_basis=tuple(target_basis),
            objectives=objectives,
            lot_size=lot_size,
            risk_reward=rr,
            risk_dollars=risk_dollars,
            reward_dollars=reward_dollars,
            valid_until_unix=valid_until,
            decided_unix=int(now_unix),
            decided_tf=mss.tf,
            observations_used=("MSSDetected:confirmed", f"structure:{mss.tf}"),
        )

    # ══════════════════════════════════════════════════════════
    # DRIVERS + CONVICTION
    # ══════════════════════════════════════════════════════════
    def _build_drivers(
        self, *, events, layer, symbol, mss, side, entry,
        entry_zone, in_ote_now,
    ) -> tuple[tuple[str, ...], dict, int]:
        drivers: list[str] = []
        support: dict = {}
        score = 0

        # driver 1 — the MSS itself
        score += 40
        drivers.append(
            f"✓ {mss.direction} MSS confirmed on {mss.tf} "
            f"@ {mss.confirm_price:.2f} (trigger sweep {mss.trigger_price:.2f})"
        )
        support["mss"] = {
            "direction": mss.direction, "tf": mss.tf,
            "confirm_price": mss.confirm_price,
            "confirm_unix": mss.confirm_unix,
            "trigger_price": mss.trigger_price,
            "reference_price": mss.reference_price,
            "target_price": mss.target_price,
        }

        # driver 2 — leg classification context
        leg_ctx = self._leg_context(events, mss.tf)
        if leg_ctx:
            outcome = leg_ctx.get("outcome", "")
            if outcome == "reversal":
                score += 25
                drivers.append(
                    f"✓ Leg classifier: {outcome} — aligns with {side} "
                    f"(was a {leg_ctx.get('direction')} leg)"
                )
            elif (side == "BUY" and leg_ctx.get("direction") == "down") or \
                 (side == "SELL" and leg_ctx.get("direction") == "up"):
                score += 10
                drivers.append(
                    f"~ Leg classifier: {outcome} on a "
                    f"{leg_ctx.get('direction')} leg — context agrees"
                )
            support["leg_context"] = leg_ctx

        # driver 3 — zone
        zone = self._zone_for_mss(layer, symbol, mss, entry)
        if zone:
            is_good = (
                (side == "BUY" and zone in ("discount", "equilibrium", "ote"))
                or (side == "SELL" and zone in ("premium", "equilibrium", "ote"))
            )
            if is_good:
                score += 15
                drivers.append(f"✓ Price in {zone} zone — favourable for {side}")
            else:
                drivers.append(f"✗ Price in {zone} zone — not ideal for {side}")
            support["zone"] = zone

        # driver 4 — OTE
        if in_ote_now:
            score += 15
            drivers.append("✓ Price is already in the OTE band — retracement hit")
        elif entry_zone[0] is not None and entry_zone[1] is not None:
            if side == "BUY" and entry_zone[1] < entry:
                drivers.append(
                    f"~ OTE projected below: {entry_zone[0]:.2f}–{entry_zone[1]:.2f} "
                    f"(pullback entry)"
                )
            elif side == "SELL" and entry_zone[0] > entry:
                drivers.append(
                    f"~ OTE projected above: {entry_zone[0]:.2f}–{entry_zone[1]:.2f} "
                    f"(pullback entry)"
                )
            else:
                drivers.append(
                    f"~ OTE band {entry_zone[0]:.2f}–{entry_zone[1]:.2f}"
                )
        support["ote"] = {
            "low": entry_zone[0], "high": entry_zone[1],
            "in_now": in_ote_now,
        }

        # driver 5 — multi-TF agreement
        mtf = self._mtf_agreement(events, side)
        if mtf["agree"]:
            score += 10
            drivers.append(
                f"✓ Multi-TF: {mtf['agree_count']} timeframe(s) agree "
                f"({mtf['agree_tfs']})"
            )
        elif mtf["disagree"]:
            score -= 10
            drivers.append(
                f"✗ Multi-TF: {mtf['disagree_count']} timeframe(s) conflict"
            )
        support["multi_tf"] = mtf

        score = max(0, min(100, score))
        return tuple(drivers), support, score

    @staticmethod
    def _score_to_conviction(score: int) -> str:
        if score >= 75: return "high"
        if score >= 50: return "medium"
        if score >= 25: return "low"
        return "none"

    # ── context helpers ────────────────────────────────────
    @staticmethod
    def _leg_context(events, tf: str) -> Optional[dict]:
        for e in reversed(events):
            if e.kind == "LegClassified" and e.payload.tf == tf:
                p = e.payload
                return {
                    "outcome": p.outcome, "direction": p.direction,
                    "confirmed_at_price": p.confirmed_at_price,
                }
        return None

    @staticmethod
    def _zone_for_mss(layer, symbol: str, mss, price: float) -> Optional[str]:
        window = layer.windows.get((symbol, mss.tf))
        if window is None:
            return None
        try:
            from src.data_structures.structures import zone_for_leg
            return zone_for_leg(price, mss.reference_price, mss.target_price)
        except Exception:
            return None

    @staticmethod
    def _mtf_agreement(events, side: str) -> dict:
        want = "bullish" if side == "BUY" else "bearish"
        agree_tfs, disagree_tfs = set(), set()
        for e in reversed(events):
            if e.kind == "MSSDetected" and e.payload.status == "confirmed":
                if e.payload.direction == want:
                    agree_tfs.add(e.payload.tf)
                else:
                    disagree_tfs.add(e.payload.tf)
        return {
            "agree": len(agree_tfs) > 0,
            "agree_count": len(agree_tfs),
            "agree_tfs": sorted(agree_tfs),
            "disagree": len(disagree_tfs) > 0,
            "disagree_count": len(disagree_tfs),
            "disagree_tfs": sorted(disagree_tfs),
        }

    # ── OTE projection ─────────────────────────────────────
    def _leg_extremes_for_mss(self, layer, symbol, mss) -> tuple:
        window = layer.windows.get((symbol, mss.tf))
        if window is None:
            return (None, None)
        return (float(mss.reference_price), float(mss.trigger_price))

    def _project_ote(self, a: float, b: float, side: str) -> list[float]:
        high, low = max(a, b), min(a, b)
        if side == "BUY":
            return [
                high - self.ote_low * (high - low),
                high - self.ote_high * (high - low),
            ]
        else:
            return [
                low + self.ote_low * (high - low),
                low + self.ote_high * (high - low),
            ]

    # ── helpers ────────────────────────────────────────────
    @staticmethod
    def _wait(
        symbol: str, now_unix: int, *, reason: str,
        decided_tf: str = "", plan_id: str = "", created_unix: int = 0,
    ) -> TradePlan:
        return TradePlan(
            plan_id=plan_id,
            created_unix=created_unix or int(now_unix),
            symbol=symbol, side="WAIT", reason=reason,
            decided_unix=int(now_unix), decided_tf=decided_tf,
        )

    @staticmethod
    def _find_last_confirmed_mss(events):
        for e in reversed(events):
            if e.kind == "MSSDetected" and e.payload.status == "confirmed":
                return e.payload
        return None

    def _atr_for_tf(self, layer, symbol: str, tf: str) -> float:
        window = layer.windows.get((symbol, tf))
        if window is None:
            return 0.0
        bars = window.bars()
        if len(bars) < 15:
            return 0.0
        trs = []
        for i in range(len(bars) - 14, len(bars)):
            b = bars[i]
            pc = bars[i - 1].close
            trs.append(max(b.high - b.low, abs(b.high - pc), abs(b.low - pc)))
        return sum(trs) / len(trs) if trs else 0.0

    def _targets_from_structure(
        self, *, layer, symbol: str, mss, n: int, atr: float,
    ) -> tuple[list[float], list[str]]:
        window = layer.windows.get((symbol, mss.tf))
        if window is None:
            return [], []
        bars = window.bars()
        if len(bars) < 3:
            return [], []
        from src.logic.fractals import analyze_full
        result = analyze_full(bars, verbose=False)
        is_bull = mss.direction == "bullish"
        ref = float(mss.confirm_price)
        if is_bull:
            candidates = [
                sw for sw in result.compressed
                if sw.swing_type == "swing_high" and sw.price > ref
            ]
            candidates.sort(key=lambda s: s.price)
        else:
            candidates = [
                sw for sw in result.compressed
                if sw.swing_type == "swing_low" and sw.price < ref
            ]
            candidates.sort(key=lambda s: -s.price)
        min_gap = self.target_min_atr * atr if atr > 0 else 0.0
        targets, basis = [], []
        last = None
        for sw in candidates:
            if last is not None and abs(sw.price - last) < min_gap:
                continue
            targets.append(float(sw.price))
            basis.append(
                f"{mss.tf} swing "
                f"{'high' if sw.swing_type == 'swing_high' else 'low'} "
                f"idx {sw.index} (unix {sw.unix_time})"
            )
            last = sw.price
            if len(targets) >= n:
                break
        return targets, basis

    def _compute_lot_size(
        self, *, symbol: str, risk_dollars: float, risk_price: float,
    ) -> Optional[float]:
        if risk_price <= 0:
            return None
        try:
            import MetaTrader5 as mt5
            info = mt5.symbol_info(symbol)
            if info is None:
                return None
            tick_value = float(info.trade_tick_value)
            tick_size = float(info.trade_tick_size)
            if tick_size <= 0 or tick_value <= 0:
                return None
            dppl = tick_value / tick_size
            if dppl <= 0:
                return None
            lots = risk_dollars / (risk_price * dppl)
            step = float(info.volume_step) if info.volume_step else 0.01
            lots = round(lots / step) * step
            vmin = float(info.volume_min) if info.volume_min else 0.01
            vmax = float(info.volume_max) if info.volume_max else 100.0
            lots = max(vmin, min(vmax, lots))
            return round(lots, 2)
        except Exception:
            return None


# ═══════════════════════════════════════════════════════════════════
# TERMINAL PRINTER — the full ticket
# ═══════════════════════════════════════════════════════════════════

def print_trade_plan(plan: TradePlan) -> None:
    """Render a complete TradePlan to the terminal."""
    line = "═" * 70

    if plan.is_wait():
        print()
        print("╔" + line + "╗")
        print(f"║  TRADE PLAN — {plan.symbol:<52}║")
        print("╠" + line + "╣")
        print(f"║  ACTION : WAIT")
        print(f"║  Reason : {plan.reason[:60]}")
        print("╚" + line + "╝")
        return

    print()
    print("╔" + line + "╗")
    print(f"║  TRADE PLAN — {plan.symbol:<52}║")
    print("╠" + line + "╣")
    if plan.plan_id:
        print(f"║  Plan ID   : {plan.plan_id}")
    print(f"║  ACTION    : {plan.side}")
    print(f"║  Conviction: {plan.conviction.upper()}  ({plan.conviction_score}/100)")
    print(f"║  Reason    : {plan.reason}")
    print("║")
    if plan.current_bid and plan.current_ask:
        print(f"║  Market    : bid {plan.current_bid:.2f}  /  ask {plan.current_ask:.2f}")
    print("╠" + line + "╣")
    print("║  DRIVERS (why this trade):")
    for d in plan.drivers:
        print(f"║    {d[:64]}")
    print("╠" + line + "╣")
    print(f"║  ENTRY     : {plan.entry_price:.2f}  ({plan.entry_type})")
    if plan.entry_zone_low and plan.entry_zone_high:
        print(f"║  OTE zone  : {plan.entry_zone_low:.2f} — {plan.entry_zone_high:.2f}"
              f"  ({'IN' if plan.in_ote_now else 'projected'})")
    if plan.ote_projected:
        print(f"║  OTE levels: {', '.join(f'{v:.2f}' for v in plan.ote_projected)}")
    print(f"║  STOP      : {plan.stop_loss:.2f}")
    if plan.stop_basis:
        print(f"║             {plan.stop_basis[:60]}")
    print("║  TARGETS   :")
    for i, tp in enumerate(plan.take_profit, 1):
        basis = plan.target_basis[i-1] if i-1 < len(plan.target_basis) else ""
        print(f"║    T{i}: {tp:.2f}  ({basis[:52]})")
    if plan.objectives:
        print("║  OBJECTIVES:")
        print(f"║    {plan.objectives[:60]}")
    print("╠" + line + "╣")
    lot = f"{plan.lot_size:.2f}" if plan.lot_size is not None else "—"
    rr = f"{plan.risk_reward:.2f}" if plan.risk_reward is not None else "—"
    print(f"║  Lot     : {lot}    R:R: {rr}")
    if plan.risk_dollars is not None and plan.reward_dollars is not None:
        print(f"║  $ Risk  : {plan.risk_dollars:.2f}    $ Reward: {plan.reward_dollars:.2f}")
    print(f"║  TF      : {plan.decided_tf}")
    if plan.created_unix:
        print(f"║  Created : unix {plan.created_unix}")
    if plan.valid_until_unix:
        print(f"║  Valid until : unix {plan.valid_until_unix}")
    print("╚" + line + "╝")


__all__ = ["TradePlan", "DecisionEngine", "print_trade_plan"]