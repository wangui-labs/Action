# src/analysis/human_gate.py
"""
Human gate — the final approval check before an order is sent to MT5.

Receives a TradePlan. Prints it (with plan_id + age). Asks the operator
to approve or reject. Returns True to execute, False to skip.

The gate is a SEPARATE module so main.py stays a thin orchestrator —
one line in main calls the gate, the gate owns the interaction.

FRESHNESS:
    The gate computes the plan's age from `created_unix`. If the age
    exceeds `stale_after_s`, the gate warns the operator — the operator
    can still approve, but knows the plan is stale. Use `stale_after_s`
    to set the warning threshold.

USAGE (from main.py):
    from src.analysis.human_gate import human_gate
    approved = human_gate(plan, dry_run=True)

BEHAVIOUR:
    • WAIT plans are printed (short block) and immediately rejected —
      the operator does not need to answer.
    • Actionable plans are printed (full block) with plan_id + age,
      and the operator is prompted: [y/N]
    • 'y' or 'yes' (case-insensitive) → True
    • anything else → False
    • EOF / Ctrl-C → False (safe cancel)
    • DRY_RUN=True → prints what would be sent, but returns False

THREADING:
    input() blocks the calling thread. In main.py the gate runs on the
    analysis thread — the main thread keeps the tick loop running.
"""
from __future__ import annotations

import logging
import time

log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# PUBLIC — the one entry point
# ═══════════════════════════════════════════════════════════════════

def human_gate(plan, *, dry_run: bool = False,
               stale_after_s: int = 300) -> bool:
    """
    Final human check before order execution.

    Args:
        plan          — a TradePlan (from src.analysis.decision)
        dry_run       — if True, the operator sees the plan + prompt,
                        but the gate returns False (no order sent)
        stale_after_s — warn the operator if the plan is older than this
                        many seconds (default 300s = 5 min). Does NOT
                        block approval — just warns.

    Returns:
        True  → approved (and dry_run is False) — execute the plan
        False → rejected, WAIT, dry_run, or cancelled
    """
    # ── print the plan ─────────────────────────────────────
    _print_plan(plan)

    if not plan.is_actionable():
        log.info("=== human gate: plan is WAIT — no execution ===")
        return False

    # ── freshness check — warn if stale ────────────────────
    age_s = _plan_age_seconds(plan)
    is_stale = age_s is not None and age_s > stale_after_s
    if is_stale:
        print(f"  ⚠  STALE — plan is {age_s:.0f}s old "
              f"(> {stale_after_s}s). The market may have moved.")
        log.warning(
            "=== human gate: plan %s is stale  age=%.0fs ===",
            plan.plan_id, age_s,
        )

    if dry_run:
        print("  DRY_RUN — this order would be sent if approved.")
        print()

    # ── ask the operator ───────────────────────────────────
    prompt = "  Approve this trade?  [y/N] " if not dry_run else \
             "  Approve (DRY_RUN — nothing sent)?  [y/N] "
    print(prompt, end="", flush=True)

    try:
        answer = input().strip().lower()
    except (EOFError, KeyboardInterrupt):
        print("\n  verification cancelled")
        log.info("=== human gate: cancelled by operator ===")
        return False

    if answer not in ("y", "yes"):
        log.info("=== human gate: operator declined  plan_id=%s ===",
                 plan.plan_id)
        print("  skipped.\n")
        return False

    log.info("=== human gate: operator approved  plan_id=%s  age=%.0fs ===",
             plan.plan_id, age_s if age_s is not None else 0)

    if dry_run:
        print("  approved (DRY_RUN) — no order sent.\n")
        log.info("=== human gate: DRY_RUN — order not sent ===")
        return False

    return True


# ═══════════════════════════════════════════════════════════════════
# INTERNAL
# ═══════════════════════════════════════════════════════════════════

def _plan_age_seconds(plan) -> float | None:
    """Seconds since the plan was created — None if no created_unix."""
    created = getattr(plan, "created_unix", 0) or getattr(plan, "decided_unix", 0)
    if not created:
        return None
    return max(0.0, time.time() - created)


def _print_plan(plan) -> None:
    """Render a TradePlan to the terminal — with plan_id and age."""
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

    age_s = _plan_age_seconds(plan)

    print()
    print("╔" + line + "╗")
    print(f"║  TRADE PLAN — {plan.symbol:<52}║")
    print("╠" + line + "╣")
    if plan.plan_id:
        print(f"║  Plan ID : {plan.plan_id}")
    print(f"║  ACTION  : {plan.side}")
    print(f"║  Reason  : {plan.reason}")
    print("║")
    print(f"║  Entry   : {plan.entry_price:.2f}  ({plan.entry_type})")
    print(f"║  Stop    : {plan.stop_loss:.2f}")
    for i, tp in enumerate(plan.take_profit, 1):
        print(f"║  T{i:<6}  : {tp:.2f}")
    print("║")
    lot = f"{plan.lot_size:.2f}" if plan.lot_size is not None else "—"
    rr = f"{plan.risk_reward:.2f}" if plan.risk_reward is not None else "—"
    print(f"║  Lot     : {lot}")
    print(f"║  R:R     : {rr}  (T1 vs stop)")
    if plan.entry_basis:
        print(f"║  Basis   : {plan.entry_basis}")
    if age_s is not None:
        print(f"║  Age     : {age_s:.0f}s  (created {plan.created_unix})")
    if plan.valid_until_unix is not None:
        print(f"║  Valid until : unix {plan.valid_until_unix}")
    print("╚" + line + "╝")


__all__ = ["human_gate"]





"""
# Rethinking the decision layer — multi-strategy, event-driven, backtest-safe

Your direction is clear now. Let me restate it back to confirm, then lay out the architecture.

---

## What you're actually asking for

### Restated requirements

| # | Requirement | Why |
|---|---|---|
| **1** | `decide()` is called **whenever a trigger condition is met** — not once at startup | So live trading sees every signal, and **backtest** replays every bar and collects all possible entries/exits |
| **1b** | The same call path runs during `catch_up` (historical) and live | Backtest == live — one code path, no "backtest mode" |
| **1c** | **No stall calls** — `decide` must never block the pipeline | It must return fast; if no signal, return WAIT; the trigger still fires next time |
| **2** | There is an **active thread that caches bid/ask/account state** continuously | So `decide()` always has a fresh market snapshot — no more `bid=None → WAIT` |
| **3** | **Freshness check** at `human_gate` — plan age + current price vs entry | Operator approves a plan; if price has moved too far, gate says no |
| **4** | Fix `plan.entry_basis` (referenced in gate but not on `TradePlan`) | Dormant AttributeError |
| **5** | Decisions are **NOT MSS-only** — multiple strategies: **MSS, consolidation, liquidity, trend, legs/retracement** | The engine must consider all of them and produce one coherent plan |

---

## The architectural shift

### Today

```
catch_up (all history) → decide ONCE (last MSS) → gate → order
live bars → Layer0/Layer1 → events → bus → (nobody listening)
```

### Target

```
                    ┌──────────────────────────────────────────────┐
                    │  MarketStateCache (active thread)            │
                    │  - bid, ask, spread, last tick, ATR          │
                    │  - account: balance, equity, margin, free    │
                    │  - refreshed every N seconds                 │
                    └──────────────────────────────────────────────┘
                                    │
                          read by decision engine
                                    │
                                    ▼
  catch_up (historical) ──┐
                          ├──► Layer0.step ──► Layer1.step ──► events → bus
  live bars (feed)      ──┘                                          │
                                                                     ▼
                                                         ┌───────────────────────┐
                                                         │  StrategyEvaluator    │
                                                         │  (subscribes to bus)  │
                                                         │  - MSS strategy       │
                                                         │  - Consolidation      │
                                                         │  - Liquidity          │
                                                         │  - Trend              │
                                                         │  - Leg retracement    │
                                                         └───────────┬───────────┘
                                                                     │ trigger fires
                                                                     ▼
                                                         ┌───────────────────────┐
                                                         │  DecisionEngine       │
                                                         │  decide(events, layer,│
                                                         │         market, ...)  │
                                                         │  → TradePlan (one)    │
                                                         └───────────┬───────────┘
                                                                     │
                                                    ┌────────────────┴────────────────┐
                                                    │                                 │
                                              actionable?                       WAIT
                                                    │                                 │
                                                    ▼                                 ▼
                                            human_gate(plan)                   log only
                                            - fresh? (re-check)
                                            - stale warn
                                            - y/N
                                                    │
                                                    ▼
                                              _send_to_order
```

---

## The five pieces to build

### Piece 1 — `MarketStateCache` (active thread)

A small daemon thread that refreshes a shared snapshot every ~1-5 seconds:

```python
# src/analysis/market_cache.py
@dataclass
class MarketState:
    bid: float | None = None
    ask: float | None = None
    spread: float | None = None
    last_tick_unix: int = 0
    # account
    balance: float | None = None
    equity: float | None = None
    margin: float | None = None
    free_margin: float | None = None
    # per-TF cached ATR / last bar close
    atr_by_tf: dict[str, float] = field(default_factory=dict)
    last_close_by_tf: dict[str, float] = field(default_factory=dict)
    # freshness
    updated_unix: int = 0

class MarketStateCache:
    def __init__(self, symbol, conn, refresh_every_s=2):
        ...
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self): self._thread.start()

    def snapshot(self) -> MarketState: return self._state  # thread-safe copy

    def _loop(self):
        while not self._stop.wait(self._interval):
            self._refresh()

    def _refresh(self):
        tick = mt5.symbol_info_tick(self.symbol)
        if tick:
            self._state.bid = tick.bid
            self._state.ask = tick.ask
            self._state.last_tick_unix = int(tick.time)
        acct = mt5.account_info()
        if acct:
            self._state.balance = acct.balance
            ...
        self._state.updated_unix = int(time.time())
```

`DecisionEngine.decide` takes `market: MarketState` (instead of `acc`). The `bid`/`ask` come from here.

> **Important:** the cache is **read-only** to the decision layer. `decide()` reads a snapshot — doesn't mutate it. That keeps `decide()` pure/testable.

---

### Piece 2 — `StrategyEvaluator` (the trigger)

Instead of "last confirmed MSS," each strategy is **its own evaluator** that reacts to bus events:

```python
# src/analysis/strategies.py
class Strategy:
    name: str
    trigger_kinds: tuple[str, ...]   # bus kinds that wake this strategy
    def evaluate(self, ev, *, events, layer, market, symbol) -> StrategyResult: ...

class MSSStrategy(Strategy):
    trigger_kinds = ("MSSDetected",)
    def evaluate(self, ev, **ctx):
        if ev.payload.status != "confirmed":
            return StrategyResult.NONE
        ...

class ConsolidationStrategy(Strategy):
    trigger_kinds = ("ConsolidationExited", "ConsolidationFormed")
    ...

class LiquidityStrategy(Strategy):
    trigger_kinds = ("MSSDetected", "LegClassified")   # sweep → grab
    ...

class TrendStrategy(Strategy):
    trigger_kinds = ("LegConfirmed", "LegClassified")
    ...

class LegRetracementStrategy(Strategy):
    trigger_kinds = ("EquilibriumProjectionUpdated",)
    ...
```

The **`StrategyEvaluator`** subscribes to the bus. When any trigger event fires, it runs **all strategies whose `trigger_kinds` include that event** → they each return a **`StrategyResult`** (direction, confidence, entry, stop, target, basis).

```python
@dataclass
class StrategyResult:
    strategy: str           # "mss" | "consolidation" | "liquidity" | ...
    side: str               # "BUY" | "SELL" | ""
    confidence: int         # 0–100
    entry_hint: float | None
    stop_hint: float | None
    targets_hint: tuple[float, ...]
    basis: str              # human-readable reason
    supporting: dict        # evidence for the plan
```

The evaluator **collects all results** for the current event and hands them to `DecisionEngine`.

---

### Piece 3 — `DecisionEngine.decide` takes multiple `StrategyResult`s

Instead of "find last MSS → build plan," `decide()` becomes:

```python
def decide(self, *, strategy_results, events, layer, market, symbol,
           now_unix) -> TradePlan:
    # 1. filter actionable results
    live = [r for r in strategy_results if r.side in ("BUY", "SELL")]
    if not live:
        return self._wait("no strategy fired an actionable signal")

    # 2. group by side — detect disagreement
    buys  = [r for r in live if r.side == "BUY"]
    sells = [r for r in live if r.side == "SELL"]
    if buys and sells:
        return self._wait("strategies disagree (BUY vs SELL)")

    side = "BUY" if buys else "SELL"
    consensus = buys if side == "BUY" else sells

    # 3. pick the strongest; combine confidence
    best = max(consensus, key=lambda r: r.confidence)
    total_conf = min(100, sum(r.confidence for r in consensus))
    conviction = self._score_to_conviction(total_conf)

    # 4. build the plan from the consensus
    entry = market.ask if side == "BUY" else market.bid
    ...
```

**Key property:** the engine is **strategy-agnostic**. It just takes `StrategyResult`s and turns the strongest consensus into a plan. Each strategy's own logic stays in its own class.

---

### Piece 4 — Historical backtest = same path

`catch_up` currently calls `layer_0.step(sym, t, snap)` which fires events. **The same subscriber wiring runs during catch-up.** So:

- **Backtest:** `bus.subscribe(MSSDetected, evaluator)` etc. **before** `catch_up()`. Every historical event triggers the evaluator → `decide()` → (optionally, in backtest mode) **record** the plan instead of prompting.
- **Live:** same subscribers, but `decide()`'s plan goes to `human_gate` and possibly `order`.

The only difference is a **mode flag**:

```python
class DecisionMode(str, Enum):
    BACKTEST = "backtest"      # record plans, no gate, no order
    LIVE     = "live"          # gate + order
    DRY_RUN  = "dry_run"       # gate, but never order
```

`run_analysis_thread(..., mode=DecisionMode.BACKTEST)` → every historical event → plan → append to a `plans.jsonl` / DataFrame. At the end, you have **every possible entry/exit across 6 months** — your backtest.

**This is what "call it in historical bars too" means:** the subscriber + `decide()` run during catch-up. Each trigger event = one decision. The bus is already there — wiring it is the only change.

> ⚠️ **Caveat:** catch-up runs `layer_0.step` for 7,750+ timestamp buckets. If every bucket fires 5 events and each fires `decide()`, that's **~40k decisions**. You'll want a debounce (e.g. per symbol+tf+event_kind, cooldown 30s simulated-time) + a cheap "no-signal fast path." But the architecture supports it.

---

### Piece 5 — `human_gate` freshness

Add to `human_gate`:

```python
def human_gate(plan, *, market: MarketState, dry_run=False,
               stale_after_s=300, max_price_move_pct=0.001) -> bool:
    # ... print plan, check is_actionable ...

    # ── freshness ──
    age = _plan_age_seconds(plan)
    if age and age > stale_after_s:
        # warn
        ...

    # ── market-move check ──
    if plan.entry_price and market.bid and market.ask:
        cur = market.ask if plan.side == "BUY" else market.bid
        move_pct = abs(cur - plan.entry_price) / plan.entry_price
        if move_pct > max_price_move_pct:
            print(f"  ⚠  price moved {move_pct*100:.2f}% since plan")
            # allow operator to decide

    # ── prompt ──
    answer = input().strip().lower()
    if answer not in ("y", "yes"): return False

    # ── RE-CHECK after 'y' — re-read market, re-check expiry ──
    if plan.is_expired(int(time.time())):
        log.warning("plan expired between prompt and approval")
        return False
    if plan.entry_price and market.bid and market.ask:
        cur = market.ask if plan.side == "BUY" else market.bid
        if (plan.side == "BUY" and cur > plan.entry_price + plan.risk_reward*plan.stop_loss) or ...:
            # optional — gate rejects if price moved past the plan
            return False
    return not dry_run
```

The `market` comes from the `MarketStateCache` — live bid/ask at the moment of approval.

---

### Piece 6 — Fix `plan.entry_basis` (trivial)

Two options:

- **Remove** the `entry_basis` line from `human_gate._print_plan` (it's a dead reference)
- **Add** `entry_basis: Optional[str] = None` to `TradePlan` and set it in `decide()`

Recommend **adding** it — `entry_basis` is a useful field (`"market"`, `"OTE 0.62"`, `"consolidation break"`, `"MSS sweep"` …). It becomes the human-readable "why this entry price."

---

## What to change, file by file

| File | Change |
|---|---|
| **new** `src/analysis/market_cache.py` | `MarketState` dataclass + `MarketStateCache` thread |
| **new** `src/analysis/strategies.py` | `Strategy` base + `MSSStrategy`, `ConsolidationStrategy`, `LiquidityStrategy`, `TrendStrategy`, `LegRetracementStrategy` + `StrategyEvaluator` (bus subscriber) |
| **new** `src/analysis/decision_runner.py` | `DecisionRunner` — orchestrates: evaluator → `decide()` → `gate` → `order` (or backtest record) |
| **modified** `src/analysis/decision.py` | `decide()` accepts `strategy_results` (multi-strategy); accepts `market` (instead of `acc`); add `entry_basis` field |
| **modified** `src/analysis/human_gate.py` | Freshness re-check; re-fetch market on approval; remove/keep `entry_basis` |
| **modified** `src/analysis/analysis.py` | `run_analysis_thread` becomes a **runner** — mode = backtest/live; wires evaluator; catch_up events also trigger decisions; long-lived `MarketStateCache` |
| **modified** `src/analysis/structures.py` | If strategies emit new payloads (e.g. `StrategyResultPayload`) — or keep `StrategyResult` internal |

---

## The `no stall` requirement (1c)

"`decide()` must never block" — what can block today?

| Potential stall | Mitigation |
|---|---|
| `MetaTrader5.symbol_info` in `_compute_lot_size` | Cache symbol info in `MarketStateCache` (refreshed every 2s). Lot sizing reads the cached copy. |
| `analyze_full(bars)` in `_targets_from_structure` | Already the expensive call. For **backtest**, `analyze_full` was already run in `Layer0.step` — **pass the precomputed `result`** into `decide()` instead of recomputing. For **live**, `Layer0.step` also just ran it; cache `result.compressed` per (symbol, tf) on the last bar. |
| `acc.refresh()` | Only if it's a network round-trip. Use `MarketStateCache` snapshot instead — the snapshot is always ready. |
| `human_gate` `input()` | **This does block** — but only when a real actionable plan reaches it. That's by design. During **backtest**, `human_gate` is bypassed entirely (`mode=BACKTEST`). |

So "no stall" means: **decision evaluation is non-blocking**, and **the gate is only invoked when the operator's decision is required** (live mode, actionable plan). Backtest never blocks.

---

## A concrete shape for `run_analysis_thread`

```python
def run_analysis_thread(*, layer, conn, acc, order, symbol,
                        dry_run=True, risk_budget=20.0, min_rr=1.5,
                        mode=DecisionMode.LIVE):
    # 1. cache thread — always on
    cache = MarketStateCache(symbol=symbol, conn=conn, refresh_every_s=2)
    cache.start()

    # 2. analysis (bus + layer_0 + layer_1)
    analysis = Analysis(layer)
    analysis.warm_up(strict=False)

    # 3. build strategies + evaluator
    strategies = [
        MSSStrategy(),
        ConsolidationStrategy(),
        LiquidityStrategy(),
        TrendStrategy(),
        LegRetracementStrategy(),
    ]
    engine = DecisionEngine(risk_budget=risk_budget, min_rr=min_rr)
    runner = DecisionRunner(
        engine=engine,
        strategies=strategies,
        market=cache,
        layer=layer,
        symbol=symbol,
        order=order,
        mode=mode,
    )
    runner.wire(analysis.bus)     # ← subscribe BEFORE catch_up

    # 4. catch_up — during this, every event → evaluator → decide()
    #    in BACKTEST mode: record plans. in LIVE mode: probably still skip
    #    historical plans? Or gate them? Decide.
    if mode == DecisionMode.BACKTEST:
        runner.enable_backtest_recording(path="plans.jsonl")
    analysis.catch_up()

    # 5. wire printers (after catch_up to keep logs clean)
    wire_printers(analysis.bus, dump_catchup=True)

    # 6. attach live feed
    safe = SafeAnalysis(analysis)
    wire_analysis_arrival(layer, safe)
    layer.feed.attach(conn)

    # live events now flow through the same runner → decide → gate → order
```

---

## On "different strategies"

Each strategy is **independent**. `MSSStrategy` is the one you have today. The others are **placeholders you'll implement**:

| Strategy | Trigger(s) | Evaluates |
|---|---|---|
| **MSS** | `MSSDetected` (confirmed) | ✓ already implemented (the `_find_last_confirmed_mss` logic) |
| **Consolidation** | `ConsolidationExited` | Range break; direction = exit_direction; basis = range box + exit price |
| **Liquidity** | `MSSDetected` (trigger sweep) or future liquidity events | Sweep of a swing high/low → grab → reversal |
| **Trend** | `LegClassified` (continuation) | Confirmed leg + continuation leg → trend-following entry |
| **Leg retracement** | `EquilibriumProjectionUpdated` | Price retraces to equilibrium / OTE zone → entry toward the leg direction |

Each strategy returns `StrategyResult`; `decide()` merges by side + confidence. **You don't have to implement all five now** — start with MSS (already there), add consolidation (uses `ConsolidationExited` — already emitted), and stub the rest.

---

## What I need before writing the code

To start implementing, I need:

1. **`src/interface/connection.py`** — to confirm what `conn` offers (does it have `symbol_info_tick`, `account_info`? Or do we call `mt5.*` directly?) and what `Account` (`acc`) is.
2. **`src/analysis/safe.py`** — `SafeAnalysis` wrapper — to know whether we wire the runner via `safe` or directly on the bus.
3. **`src/pipeline/access.py`** — `wire_analysis_arrival` — the exact callback signature (`safe.on_time`?).

Once I have those I can write:
- `market_cache.py` (concrete MT5 refresh logic)
- `strategies.py` (MSS + Consolidation fully implemented; others as stubs)
- `decision_runner.py` (wires evaluator → decide → gate/record)
- the multi-strategy `decide()` signature change
- the `human_gate` freshness additions
- the `run_analysis_thread` rewrite

---

## Summary

| Question | Answer |
|---|---|
| **Why only MSS today?** | `decide()` calls `_find_last_confirmed_mss` directly — no strategy abstraction. Your architecture needs **strategies as first-class objects** that each react to their own trigger kinds on the bus. |
| **Why called only once?** | Nothing subscribes to the bus to call `decide()` again. `run_analysis_thread` calls it once after catch-up. The fix is a **`DecisionRunner`** subscribing to events. |
| **How to backtest?** | Run the **same runner** during `catch_up` (mode=`BACKTEST`) — every trigger event → decide → record. Same code as live, different output. |
| **Where does `bid/ask` come from?** | A **`MarketStateCache`** daemon thread, refreshed every 2s. `decide` reads a snapshot — never blocks. |
| **How to not stall?** | Cache symbol info + ATR in the cache; reuse the `analyze_full` result from `Layer0.step` instead of recomputing; backtest skips `human_gate`. |
| **What triggers a decision?** | **Any bus event matching a strategy's `trigger_kinds`** — MSS, consolidation exit, leg confirmed, equilibrium update, etc. |
| **What does `human_gate` need?** | Freshness check (age + price move), re-check after `y`, and the `entry_basis` field it already references. |

Send me `connection.py` + `safe.py` + `access.py` and I'll write the concrete code for `MarketStateCache`, the `Strategy` base + `MSSStrategy` + `ConsolidationStrategy`, `DecisionRunner`, and the `decide()` signature change.











# You're right — `MarketWatch` has the tick data we need

Confirmed from `marketwatch.py`:

```python
mw.tick("XAUUSDm")   → {"bid": ..., "ask": ..., "time": int}
mw.snapshot("XAUUSDm") → SymbolSnapshot(bid, ask, time, digits, point,
                                         pip_size, tick_size, tick_value, ...)
```

`MarketWatch` is **stateless, read-only, talks straight to `mt5`** — no `Connection` needed. `mw.snapshot(symbol)` gives you bid/ask **plus** `tick_size`, `tick_value`, `stops_level`, `trade_allowed`, `session_open` — everything `DecisionEngine` needs for sizing, stop validation, and the "is the market open?" check.

So the **market-state cache** I proposed doesn't need a new MT5 layer — it just needs a thread that calls `mw.snapshot(symbol)` every couple of seconds and stores the latest `SymbolSnapshot`. `DecisionEngine` reads `market.snapshot(symbol)` from that cache instead of `acc.bid/ask`.

---

## What we now have, concretely

| Piece | Available where | What it gives us |
|---|---|---|
| `MarketWatch.snapshot(symbol)` | `src/interface/marketwatch.py` | Live `SymbolSnapshot` — bid, ask, digits, pip_size, tick_value, stops_level, trade_allowed |
| `Connection.get_tick(symbol)` | `src/interface/connection.py` | Current tick dict (calls `mt5.symbol_info_tick`) |
| `Connection.health()` | `src/interface/connection.py` | `balance`, `equity`, `currency`, `trade_allowed` |
| `MarketData` (cached history) | `src/pipeline/access.py` | Historical bars |
| `DataLayer` | `src/pipeline/access.py` | `bars()`, `last()`, `snapshot()` per symbol |
| `wire_analysis_arrival(layer, analysis)` | `src/pipeline/access.py` | Calls `analysis.on_time(sym, candle.utc_time, {tf})` on each new closed bar |
| `LiveFeed` | `src/pipeline/fetch.py` | Already attached to `conn.on_tick` — fires per tick |
| `EventBus.replay()` | `src/analysis/events.py` | Full event log — the decision engine reads it |
| `SafeAnalysis` | `src/analysis/safe.py` | Wraps `Analysis.on_time` — exceptions logged, not fatal |

So the wiring is **cleaner than I thought** — everything exists. Only the **MarketStateCache** thread and the **StrategyEvaluator / DecisionRunner** need to be built.

---

## ⚠️ Important: how does `MarketWatch` know the current tick?

`MarketWatch.tick(symbol)` calls `mt5.symbol_info_tick(symbol)` — that's **a live MT5 call every time**, and it only works if:
- `mt5.initialize()` has been called (the `Connection` did that)
- the symbol is selected in Market Watch (`mw._ensure(symbol)` handles that)

So `MarketWatch` **must be called after** `Connection._startup()` has run (`mt5.initialize()` succeeded). In `run_analysis_thread`, `conn` is passed in already-connected — so `mw = MarketWatch()` works fine as long as `conn.connected` is True.

**But** — `mt5.symbol_info_tick` is a **blocking call** to the terminal. If it's called from a background thread every 2s, that's fine. If it's called from the decision path on every `decide()`, that's a potential stall (requirement 1c: **no stall**). That's exactly why we want the **MarketStateCache** — one thread, one refresh per 2s, snapshot read is free.

---

## The revised plan — now with the real pieces

### 1. `MarketStateCache` — thin wrapper around `MarketWatch`

```python
# src/analysis/market_state.py
from __future__ import annotations
import threading, time, logging
from dataclasses import dataclass
from typing import Optional

from src.interface.marketwatch import MarketWatch, SymbolSnapshot

log = logging.getLogger(__name__)

@dataclass
class MarketState:
    symbol: str
    snapshot: Optional[SymbolSnapshot] = None
    last_tick_unix: int = 0
    last_refresh_unix: int = 0
    error: Optional[str] = None

class MarketStateCache:
    """
    Active thread that caches MarketWatch.snapshot(symbol) every `interval_s`.

    Why: MT5's symbol_info_tick is a blocking IPC call. Calling it from the
    decision path would stall. This thread does the blocking call once per
    interval, and decide() reads the cached snapshot — zero stall.
    """

    def __init__(self, mw: MarketWatch, symbol: str, *, interval_s: float = 2.0):
        self._mw = mw
        self._symbol = symbol
        self._interval = float(interval_s)
        self._state = MarketState(symbol=symbol)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._loop, name=f"MarketStateCache[{symbol}]", daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def get(self) -> MarketState:
        with self._lock:
            return self._state

    def _loop(self) -> None:
        # first refresh immediately
        self._refresh()
        while not self._stop.wait(self._interval):
            self._refresh()

    def _refresh(self) -> None:
        try:
            snap = self._mw.snapshot(self._symbol)
            with self._lock:
                self._state = MarketState(
                    symbol=self._symbol,
                    snapshot=snap,
                    last_tick_unix=snap.time,
                    last_refresh_unix=int(time.time()),
                    error=None,
                )
        except Exception as e:
            log.warning("MarketStateCache refresh failed: %s", e)
            with self._lock:
                self._state = MarketState(
                    symbol=self._symbol,
                    snapshot=self._state.snapshot,   # keep last good
                    last_tick_unix=self._state.last_tick_unix,
                    last_refresh_unix=int(time.time()),
                    error=str(e),
                )
```

**Read path:** `cache.get().snapshot` → a `SymbolSnapshot` → `bid`, `ask`, `pip_size`, `trade_allowed`. **Zero I/O.**

**Lot sizing** can also use `snapshot.tick_value` and `snapshot.tick_size` — no `mt5.symbol_info()` in `_compute_lot_size`. That removes another blocking call from the decision path.

---

### 2. `Strategy` + `StrategyEvaluator`

Reuse the existing event kinds you already publish:

```python
# src/analysis/strategies.py
from dataclasses import dataclass
from typing import Optional
from src.analysis.events import Event
from src.analysis import structures as s

@dataclass
class StrategyResult:
    strategy: str             # "mss" | "consolidation" | "liquidity" | "trend" | "leg_retracement"
    side: str                 # "BUY" | "SELL" | "" (empty = no signal)
    confidence: int           # 0–100
    entry_hint: Optional[float] = None
    stop_hint: Optional[float] = None
    targets_hint: tuple[float, ...] = ()
    basis: str = ""
    supporting: dict = None

    def is_actionable(self) -> bool:
        return self.side in ("BUY", "SELL") and self.confidence > 0

class Strategy:
    """A strategy reacts to specific bus event kinds."""
    name: str = "base"
    trigger_kinds: tuple[str, ...] = ()

    def evaluate(self, ev: Event, *, events: list[Event], layer, market,
                 symbol: str, now_unix: int) -> Optional[StrategyResult]:
        raise NotImplementedError
```

**`MSSStrategy`** — the existing logic, moved out of `DecisionEngine`:

```python
class MSSStrategy(Strategy):
    name = "mss"
    trigger_kinds = ("MSSDetected",)

    def evaluate(self, ev, *, events, layer, market, symbol, now_unix):
        p = ev.payload
        if p.status != "confirmed":
            return None
        # stale filter — reject MSS older than N bars
        age_bars = (now_unix - p.confirm_unix) / 60
        if age_bars > 60:   # 1 hour on any TF — tune
            return None
        side = "BUY" if p.direction == "bullish" else "SELL"
        return StrategyResult(
            strategy="mss",
            side=side,
            confidence=40,     # base — the rest comes from context drivers
            entry_hint=None,   # filled by DecisionEngine from market.ask/bid
            stop_hint=p.trigger_price,
            targets_hint=(p.target_price,),
            basis=f"{p.direction} MSS confirmed on {p.tf} @ {p.confirm_price:.2f}",
            supporting={"mss": {...}},
        )
```

**`ConsolidationStrategy`** — a new one, using events you already publish:

```python
class ConsolidationStrategy(Strategy):
    name = "consolidation"
    trigger_kinds = ("ConsolidationExited",)

    def evaluate(self, ev, *, events, layer, market, symbol, now_unix):
        p = ev.payload
        if p.state != "exited" or not p.exit_direction:
            return None
        side = "BUY" if p.exit_direction == "up" else "SELL"
        # breakout of a confirmed range — entry at breakout, stop at opposite side
        # confidence scales with how tight the range was, how many inside candles, etc.
        conf = 30
        if p.range_pips and p.range_pips < 50:
            conf += 10
        if p.candles_inside >= 8:
            conf += 10
        return StrategyResult(
            strategy="consolidation",
            side=side,
            confidence=conf,
            entry_hint=p.exit_price,
            stop_hint=p.range_low if side == "SELL" else p.range_high,
            targets_hint=(),
            basis=f"Consolidation exited {p.exit_direction} @ {p.exit_price:.2f} "
                  f"(range {p.range_low:.2f}–{p.range_high:.2f})",
        )
```

**`LiquidityStrategy`, `TrendStrategy`, `LegRetracementStrategy`** — stubs for now (return None), fill in later.

---

### 3. `StrategyEvaluator` — the bus subscriber

```python
class StrategyEvaluator:
    def __init__(self, strategies: list[Strategy], *, layer, market, symbol):
        self.strategies = strategies
        self._layer = layer
        self._market = market
        self._symbol = symbol

    def wire(self, bus):
        for st in self.strategies:
            for kind in st.trigger_kinds:
                bus.subscribe(kind, self._on_event)

    def _on_event(self, ev: Event) -> list[StrategyResult]:
        if ev.symbol != self._symbol:
            return []
        now_unix = ev.unix
        events = ev.bus.replay() if hasattr(ev, "bus") else ...
        # read layer's current windows as the "as of" view
        return [r for st in self.strategies
                  for r in [st.evaluate(ev, events=events, layer=self._layer,
                                         market=self._market.get(),
                                         symbol=self._symbol, now_unix=now_unix)]
                  if r is not None]
```

Note: `ev` doesn't currently carry `.bus` — the evaluator needs access to the full event log. Either:
- `StrategyEvaluator` holds a reference to `bus` and calls `bus.replay()` (or a bounded tail of it), or
- `evaluate` gets only `ev` and the last N events (a rolling buffer maintained by the evaluator).

**For backtest:** the evaluator needs `events` = the historical events up to `ev`. The `bus.replay()` gives all events so far — that's correct for backtest (the evaluator sees the full history up to the current bar, no lookahead because only past events are in the log).

---

### 4. `DecisionEngine.decide` — multi-strategy signature

```python
def decide(self, *, strategy_results: list[StrategyResult],
           events: list[Event], layer, market: MarketState,
           symbol: str, now_unix: int) -> TradePlan:
    # 1. filter to actionable
    live = [r for r in strategy_results if r.is_actionable()]
    if not live:
        return self._wait(symbol, now_unix, reason="no strategy fired")

    # 2. group by side
    buys = [r for r in live if r.side == "BUY"]
    sells = [r for r in live if r.side == "SELL"]
    if buys and sells:
        return self._wait(symbol, now_unix, reason="strategies disagree (BUY vs SELL)")

    side = "BUY" if buys else "SELL"
    consensus = buys or sells

    # 3. pick strongest + sum confidence
    best = max(consensus, key=lambda r: r.confidence)
    total_conf = min(100, sum(r.confidence for r in consensus))
    conviction = self._score_to_conviction(total_conf)

    # 4. market snapshot — from cache, not acc
    snap = market.snapshot
    if snap is None or not snap.trade_allowed:
        return self._wait(symbol, now_unix, reason="market unavailable")
    entry = snap.ask if side == "BUY" else snap.bid

    # 5. stop — from the best strategy's hint
    stop = best.stop_hint
    if stop is None:
        return self._wait(symbol, now_unix, reason="no stop basis from strategy")

    # 6. targets
    targets = list(best.targets_hint)
    if not targets:
        targets = self._targets_from_structure(...)   # fallback (existing)

    # 7. RR / lot size / etc. — same as today, but lot uses snap.tick_value
    lot = self._compute_lot_size_from_snapshot(snap, risk_price=risk)

    # 8. build plan with entry_basis
    return TradePlan(
        plan_id=f"{best.strategy}-{ev.tf}-{ev.confirm_unix}-{side}",  # or from event
        ...
        entry_basis=f"{best.strategy} @ {best.basis}",
        ...
    )
```

---

### 5. `human_gate` — freshness from `market`

```python
def human_gate(plan, *, market: MarketState, dry_run=False,
               stale_after_s=300, max_price_move_pct=0.001) -> bool:
    _print_plan(plan)
    if not plan.is_actionable():
        return False

    # freshness — age
    age_s = _plan_age_seconds(plan)
    if age_s and age_s > stale_after_s:
        print(f"  ⚠  STALE — plan is {age_s:.0f}s old")
        log.warning("human_gate: stale plan %s age=%.0fs", plan.plan_id, age_s)

    # freshness — price move
    snap = market.snapshot
    if snap and plan.entry_price:
        cur = snap.ask if plan.side == "BUY" else snap.bid
        move_pct = abs(cur - plan.entry_price) / plan.entry_price
        if move_pct > max_price_move_pct:
            print(f"  ⚠  price moved {move_pct*100:.2f}% since plan "
                  f"(entry {plan.entry_price:.2f} → now {cur:.2f})")
            log.warning("human_gate: price moved %.2f%% since plan",
                        move_pct * 100)

    # prompt
    answer = input("  Approve this trade?  [y/N] ").strip().lower()
    if answer not in ("y", "yes"):
        return False

    # re-check after y
    if plan.is_expired(int(time.time())):
        log.warning("human_gate: plan expired between prompt and approval")
        return False
    if snap and plan.entry_price:
        cur = snap.ask if plan.side == "BUY" else snap.bid
        move_pct = abs(cur - plan.entry_price) / plan.entry_price
        if move_pct > max_price_move_pct * 2:   # hard limit at approval
            log.warning("human_gate: price moved %.2f%% at approval — reject",
                        move_pct * 100)
            return False

    return not dry_run
```

---

### 6. `DecisionRunner` — the orchestrator

```python
# src/analysis/decision_runner.py
class DecisionMode(str, Enum):
    BACKTEST = "backtest"   # record only, no gate, no order
    LIVE     = "live"       # gate + order
    DRY_RUN  = "dry_run"    # gate, but never order

class DecisionRunner:
    def __init__(self, *, engine, strategies, evaluator, market_cache,
                 layer, symbol, order, mode, backtest_path=None):
        ...

    def wire(self, bus):
        # subscribe the evaluator — every trigger event wakes a strategy
        for st in self.strategies:
            for kind in st.trigger_kinds:
                bus.subscribe(kind, self._on_event)
        self._bus = bus

    def _on_event(self, ev):
        if ev.symbol != self._symbol:
            return
        # run the evaluator — collect StrategyResults for this event
        results = self._evaluator.run(ev)
        if not results:
            return
        # decide
        plan = self._engine.decide(
            strategy_results=results,
            events=self._bus.replay(),
            layer=self._layer,
            market=self._market_cache.get(),
            symbol=self._symbol,
            now_unix=ev.unix,
        )
        if plan.is_wait():
            self._record(plan)   # backtest: still record WAITs if you want
            return
        # actionable
        if self._mode == DecisionMode.BACKTEST:
            self._record(plan)
            return
        approved = human_gate(plan, market=self._market_cache.get(),
                              dry_run=(self._mode == DecisionMode.DRY_RUN))
        if approved:
            _send_to_order(plan, self._order)

    def _record(self, plan):
        # append to plans.jsonl (backtest) or a rolling list
        ...
```

`run_analysis_thread`:

```python
def run_analysis_thread(*, layer, conn, acc, order, symbol,
                        dry_run=True, risk_budget=20.0, min_rr=1.5,
                        mode=DecisionMode.LIVE, backtest_path=None):
    mw = MarketWatch()
    cache = MarketStateCache(mw, symbol, interval_s=2.0)
    cache.start()

    analysis = Analysis(layer)
    analysis.warm_up(strict=False)

    strategies = [MSSStrategy(), ConsolidationStrategy(),
                  LiquidityStrategy(), TrendStrategy(), LegRetracementStrategy()]
    evaluator = StrategyEvaluator(strategies, layer=layer, market=cache, symbol=symbol)
    engine = DecisionEngine(risk_budget=risk_budget, min_rr=min_rr)
    runner = DecisionRunner(engine=engine, strategies=strategies,
                            evaluator=evaluator, market_cache=cache,
                            layer=layer, symbol=symbol, order=order,
                            mode=mode, backtest_path=backtest_path)

    # subscribe BEFORE catch_up — so historical events also fire decisions
    runner.wire(analysis.bus)

    analysis.catch_up()         # every historical trigger → decide() → record/gate

    wire_printers(analysis.bus, dump_catchup=True)

    safe = SafeAnalysis(analysis)
    wire_analysis_arrival(layer, safe)
    layer.feed.attach(conn)

    # live: everything continues through the same runner
```

---

## ⚠️ Things I need to flag

### 1. `MarketStateCache` needs `mw.snapshot(symbol)` — and `mw._ensure(symbol)`

`mw.snapshot` calls `mt5.symbol_info_tick` and `mt5.symbol_info` — **both blocking** — so the cache thread calling it every 2s is fine. But **only works if `mt5.initialize()` already ran**. That happens in `Connection._startup()`. If `run_analysis_thread` runs after `main.py` created `Connection`, `mt5` is initialized. ✅ (Your logs show `MT5 connected: terminal_connected=True` — so `mt5.initialize()` ran.)

### 2. `mw.snapshot` returns `SymbolSnapshot` — but you said "acc.bid/acc.ask are None"

`MarketWatch` is **not** `acc`. The `Account` (`acc`) object in `run_analysis_thread` is a **separate** thing — `DecisionEngine` reads `acc.bid`/`acc.ask` and gets `None`. **Switching the decision layer to read `market.snapshot` (from `MarketWatch`) fixes this** — `mw.tick(symbol)` returns `{"bid", "ask", "time"}` and `mw.snapshot` adds `tick_value`, `tick_size`, etc. So the source of truth for bid/ask becomes **`MarketWatch`** (through `MarketStateCache`) — not `acc`.

The `Account` object (`acc`) is presumably from a different interface (or a dataclass that doesn't fetch live prices). **We stop using it for prices.** We may still use it for balance/equity — or get that from `conn.health()` (which gives `balance`, `currency`, `trade_allowed`).

### 3. `entry_basis` — fix is trivial

Add to `TradePlan`:
```python
entry_basis: Optional[str] = None
```
Set it in `decide()` from `best.basis` (the winning strategy's reason). `human_gate._print_plan` already reads `plan.entry_basis` — once the field exists, that line stops being a dormant AttributeError.

### 4. `_find_last_confirmed_mss` staleness — fixed by strategies

When `MSSStrategy.evaluate` checks `age_bars`, a 3-month-old MSS won't fire. The strategy only reacts when **its own trigger event fires on the bus** — which is *at the moment the MSS was confirmed* (in backtest) or *just now* (in live). So the "stale MSS picked from catch-up log" problem **disappears** with the event-driven design — the evaluator doesn't scan for "last confirmed MSS", it **reacts to the event when it happens**.

### 5. Backtest — `bus.replay()` grows

During catch_up (7,750 steps, 18,055 events), each trigger calls `bus.replay()` — which returns a **list copy of the full log**. That's `O(N)` per trigger → `O(N²)` over the run. **For backtest, you'll want to pass a bounded tail** (e.g. last 500 events) or have the evaluator maintain its own rolling buffer. But the **first pass** can use `bus.replay()` and optimize if it's slow.

### 6. `DecisionRunner._on_event` — `ev.unix` is the event time, not wall clock

In backtest, `now_unix = ev.unix` is **the simulated time** — so `valid_until`, `age_seconds`, etc. are relative to the historical bar. That's correct for backtest. In live, `ev.unix` is the live timestamp — also correct.

### 7. `human_gate` in backtest — **skip it entirely**

`mode=DecisionMode.BACKTEST` → the runner calls `_record(plan)` and **never** calls `human_gate`. The gate's `input()` would block the backtest for minutes per signal. So mode separation is required.

---

## Summary — what to build

| Component | File | Status |
|---|---|---|
| `MarketStateCache` + `MarketState` | **new** `src/analysis/market_state.py` | To build — thin wrapper around `MarketWatch` |
| `Strategy` + `StrategyResult` + `MSSStrategy` + `ConsolidationStrategy` + 3 stubs | **new** `src/analysis/strategies.py` | To build — MSS logic moved from `DecisionEngine`; consolidation is new; others stubbed |
| `StrategyEvaluator` | in `strategies.py` | Bus subscriber, runs strategies on trigger events |
| `DecisionRunner` + `DecisionMode` | **new** `src/analysis/decision_runner.py` | Subscribes evaluator; calls `decide` → `gate`/`record` |
| `DecisionEngine.decide` — multi-strategy + `market` | **edit** `src/analysis/decision.py` | Signature change; add `entry_basis`; use `market.snapshot` instead of `acc` |
| `human_gate` — freshness from `market` | **edit** `src/analysis/human_gate.py` | Add price-move check; re-check after y |
| `run_analysis_thread` — runner + cache | **edit** `src/analysis/analysis.py` | Mode enum, wire runner before catch_up, start cache |

**Not needed:**
- `Connection` changes — already provides `get_tick`, `health`
- `MarketWatch` changes — already provides `snapshot`
- `wire_analysis_arrival` — already works; just call it after `runner.wire`
- `SafeAnalysis` — unchanged

---

## Next concrete step

I can write the **full code** for the first three new files (`market_state.py`, `strategies.py` with MSS + Consolidation + stubs, `decision_runner.py`) and the **edits** to `decision.py` + `human_gate.py` + `analysis.py` — **as a single PR-style set of diffs**.

Before I do, two questions:

1. **Backtest recording format** — you said "so I can see all possible entries and exits." Do you want the plans recorded as:
   - **JSONL** (`plans.jsonl` — one JSON per line) — easy to grep/parse later
   - **CSV** — for Excel/pandas
   - **in-memory list** (returned at the end of `catch_up`) — simple, but doesn't survive a crash

   Recommend **JSONL** — `plans.jsonl` alongside `log.log`, one entry per actionable plan (WAITs optional — maybe only record actionable to keep it small).

2. **The "trigger" for a decision** — for backtest, the runner fires on **every** matching bus event. With 18k events and 5 strategies, that could be ~30k `decide()` calls in catch_up. Each `decide()` is fast (no MT5 calls — all from `MarketStateCache` + `layer`), so ~30k calls = seconds. But **the `_targets_from_structure` fallback calls `analyze_full`** (O(n²)) — that **must** be cached (pass the already-computed `result` from `Layer0`). Need to confirm: is `result.compressed` reachable from the strategy/runner, or do we need to add a small cache (`layer_0._last_result[(symbol, tf)]`)?

   **Question:** should the runner keep its own last-result cache keyed by `(symbol, tf)` — written by `Layer0.step` — or should `Layer0` expose `last_result(symbol, tf)`?

   I'd recommend: `Layer0` already has `result = analyze_full(bars)` per step — add `self._last_results[(symbol, tf)] = result` and a `last_result(symbol, tf)` accessor. Then `_targets_from_structure` reads that instead of recomputing. **That's a 2-line addition to `layer_0.py`** and removes the biggest stall risk in the decision path.

Once you answer 1 and 2, I'll write the code.
"""