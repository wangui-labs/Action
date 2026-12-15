# src/interface/connection.py
"""
Connection — the single MT5 session owner and tick-event dispatcher.

Typical use
───────────
    def on_tick(symbol: str, tick: dict) -> None:
        print(symbol, tick["bid"], tick["ask"], tick["time_msc"])

    with Connection() as conn:
        conn.watch("XAUUSDm")
        conn.on_tick(on_tick)
        conn.run_loop()

Nothing else in the project should call:

    mt5.initialize()
    mt5.shutdown()

This module owns:
    - MT5 bridge startup and shutdown
    - terminal/account health checks
    - symbol validation and Market Watch selection
    - current tick retrieval
    - new-tick dispatching
    - connection state notifications

This module does not own:
    - candle construction
    - fractal or consolidation detection
    - trade decisions
    - position sizing
    - sending orders

Tick-event semantics
────────────────────
MT5's Python API has no push feed. This module polls
`mt5.symbol_info_tick(symbol)` and emits a callback only when
`tick.time_msc` advances for that symbol.

Subscribers receive one callback per new MT5 tick rather than one
callback per loop iteration.

Tick callback signature
───────────────────────
    fn(symbol: str, tick: dict) -> None

Tick payload:
    {
        "bid": float,
        "ask": float,
        "last": float,
        "volume": float,
        "time": int,       # Unix seconds
        "time_msc": int,   # Unix milliseconds
        "flags": int,
    }

Connection-state callback signature
───────────────────────────────────
    fn(kind: str, state: dict) -> None

Possible connection-state event kinds:
    "connected"
    "disconnected"
    "terminal_unavailable"
"""
from __future__ import annotations

import logging
import time
from typing import Callable, Optional

import MetaTrader5 as mt5


log = logging.getLogger(__name__)


class MT5ConnectionError(RuntimeError):
    """Raised when MT5 refuses a connection or symbol operation."""

    def __init__(self, action: str, code: int, message: str):
        self.action = action
        self.code = code
        self.message = message
        super().__init__(f"{action} failed [{code}]: {message}")


TickCallback = Callable[[str, dict], None]
ConnectionStateCallback = Callable[[str, dict], None]


def _require_symbol(symbol: str) -> str:                      # ← RESTORED
    """Validate a symbol string; raise MT5ConnectionError if empty."""
    if not symbol or not isinstance(symbol, str) or not symbol.strip():
        raise MT5ConnectionError("require_symbol", -1, "empty symbol")
    return symbol.strip()


class Connection:
    """
    Owns the MT5 Python bridge and emits one event per new tick per symbol.

    This is intentionally an interface layer only. It does not make
    analysis decisions and does not submit orders.
    """

    def __init__(
        self,
        *,
        loop_sleep_s: float = 0.02,
        health_check_every_s: float = 5.0,
    ):
        if loop_sleep_s <= 0:
            raise ValueError("loop_sleep_s must be greater than zero")
        if health_check_every_s <= 0:
            raise ValueError("health_check_every_s must be greater than zero")

        self._connected: bool = False

        self._tick_callbacks: list[TickCallback] = []
        self._connection_callbacks: list[ConnectionStateCallback] = []

        self._symbols: set[str] = set()
        self._last_tick_msc: dict[str, int] = {}

        self._loop_sleep_s: float = float(loop_sleep_s)
        self._health_check_every_s: float = float(health_check_every_s)
        self._last_health_check_monotonic: float = 0.0

        self._stopping: bool = False
        self._terminal_unavailable_reported: bool = False

    # ══════════════════════════════════════════════════════════
    # Context manager
    # ══════════════════════════════════════════════════════════
    def __enter__(self) -> "Connection":
        """Open the MT5 bridge for use in a `with Connection()` block."""
        self._startup()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Always stop the loop and shut down MT5 when leaving the block."""
        self.disconnect()

    # ══════════════════════════════════════════════════════════
    # State
    # ══════════════════════════════════════════════════════════
    @property
    def connected(self) -> bool:
        """True after successful startup and before disconnect()."""
        return self._connected

    @property
    def watched_symbols(self) -> tuple[str, ...]:
        """Read-only snapshot of symbols currently being polled."""
        return tuple(sorted(self._symbols))

    # ══════════════════════════════════════════════════════════
    # Lifecycle
    # ══════════════════════════════════════════════════════════
    def _startup(self) -> None:
        """
        Initialize MT5 and verify terminal/account availability.

        This remains named `_startup()` to preserve compatibility with
        existing code. Prefer calling `connect()` or using `with Connection()`.
        """
        if self._connected:
            return

        if not mt5.initialize():
            code, message = mt5.last_error()
            raise MT5ConnectionError("initialize", code, message)

        terminal = mt5.terminal_info()
        account = mt5.account_info()

        if terminal is None or account is None:
            code, message = mt5.last_error()
            mt5.shutdown()
            raise MT5ConnectionError(
                "terminal_info/account_info",
                code,
                message or "terminal or account unavailable",
            )

        self._connected = True
        self._stopping = False
        self._terminal_unavailable_reported = False
        self._last_health_check_monotonic = 0.0

        state = self.health()

        log.info(
            "MT5 connected: terminal_connected=%s account=%s balance=%.2f %s "
            "trade_allowed=%s",
            state["terminal_connected"],
            state["account_login"],
            state["balance"] or 0.0,
            state["currency"] or "",
            state["trade_allowed"],
        )

        print(f"connected  : {state['terminal_connected']}")
        print(f"account    : {state['account_login']}")
        print(f"balance    : {state['balance']:.2f} {state['currency']}")
        print(f"trading    : {state['trade_allowed']}")

        self._emit_connection_state("connected", state)

    def connect(self) -> None:
        """Public alias for `_startup()`."""
        self._startup()

    def disconnect(self) -> None:
        """
        Stop the polling loop, close MT5, and clear tick de-duplication state.

        Clearing `_last_tick_msc` is important if the same Connection
        instance is later connected again.
        """
        self.stop()

        was_connected = self._connected

        if self._connected:
            mt5.shutdown()

        self._connected = False
        self._last_tick_msc.clear()
        self._last_health_check_monotonic = 0.0
        self._terminal_unavailable_reported = False

        if was_connected:
            state = {
                "connected": False,
                "terminal_connected": False,
                "trade_allowed": False,
                "account_login": None,
                "balance": None,
                "currency": None,
            }
            log.info("MT5 disconnected")
            self._emit_connection_state("disconnected", state)

    # ══════════════════════════════════════════════════════════
    # Health and symbol access
    # ══════════════════════════════════════════════════════════
    def health(self) -> dict:
        """
        Return a small terminal/account health snapshot.

        This method reports status only. It does not reconnect, stop the
        loop, create a trade, or make any trading decision.
        """
        empty_state = {
            "connected": False,
            "terminal_connected": False,
            "trade_allowed": False,
            "account_login": None,
            "balance": None,
            "currency": None,
        }

        if not self._connected:
            return empty_state

        terminal = mt5.terminal_info()
        account = mt5.account_info()

        if terminal is None or account is None:
            return empty_state

        return {
            "connected": True,
            "terminal_connected": bool(terminal.connected),
            "trade_allowed": bool(account.trade_allowed),
            "account_login": int(account.login),
            "balance": float(account.balance),
            "currency": str(account.currency),
        }

    def ensure_symbol(self, symbol: str) -> None:
        """
        Confirm that a symbol exists and is selected in MT5 Market Watch.

        Raises MT5ConnectionError if:
            - MT5 is not connected;
            - the symbol does not exist; or
            - MT5 cannot select the symbol.
        """
        if not self._connected:
            raise MT5ConnectionError("ensure_symbol", -1, "not connected")

        symbol = _require_symbol(symbol)

        info = mt5.symbol_info(symbol)
        if info is None:
            code, message = mt5.last_error()
            raise MT5ConnectionError(
                "symbol_info",
                code,
                message or f"symbol not found: {symbol}",
            )

        if not info.visible and not mt5.symbol_select(symbol, True):
            code, message = mt5.last_error()
            raise MT5ConnectionError(
                "symbol_select",
                code,
                message or f"could not select symbol: {symbol}",
            )

    def get_tick(self, symbol: str) -> dict:
        """
        Return the current tick for one symbol.

        This does not invoke subscribers and does not alter the new-tick
        de-duplication state used by `run_loop()`.
        """
        if not self._connected:
            raise MT5ConnectionError("get_tick", -1, "not connected")

        symbol = _require_symbol(symbol)
        self.ensure_symbol(symbol)

        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            code, message = mt5.last_error()
            raise MT5ConnectionError(
                "symbol_info_tick",
                code,
                message or f"no tick available for {symbol}",
            )

        return self._tick_payload(tick)

    # ══════════════════════════════════════════════════════════
    # Subscription
    # ══════════════════════════════════════════════════════════
    def watch(self, *symbols: str) -> None:
        """
        Add symbols for the loop to poll.

        Symbols are verified and selected in Market Watch before being
        added. Calling this method more than once is additive.
        """
        for symbol in symbols:
            if not symbol:
                continue

            symbol = _require_symbol(symbol)
            self.ensure_symbol(symbol)
            self._symbols.add(symbol)

    def unwatch(self, *symbols: str) -> None:
        """
        Stop polling the supplied symbols.

        This does not remove them from MT5 Market Watch. It only removes
        them from this Connection instance's polling list.
        """
        for symbol in symbols:
            if not symbol:
                continue

            symbol = str(symbol).strip()
            self._symbols.discard(symbol)
            self._last_tick_msc.pop(symbol, None)

    def on_tick(self, callback: TickCallback) -> None:
        """
        Register one callback invoked once per new tick.

        Callback signature:
            callback(symbol: str, tick: dict) -> None

        A callback error is logged but does not block other callbacks.
        """
        if callback not in self._tick_callbacks:
            self._tick_callbacks.append(callback)

    def on_connection_state(self, callback: ConnectionStateCallback) -> None:
        """
        Register a connection-state callback.

        Callback signature:
            callback(kind: str, state: dict) -> None

        Current event kinds:
            connected
            disconnected
            terminal_unavailable
        """
        if callback not in self._connection_callbacks:
            self._connection_callbacks.append(callback)

    # ══════════════════════════════════════════════════════════
    # Polling loop
    # ══════════════════════════════════════════════════════════
    def run_loop(self, sleep_s: Optional[float] = None) -> None:
        """
        Blocking tick-polling loop.

        Polls watched symbols and dispatches only new MT5 ticks. Stops
        after `stop()` is called or if KeyboardInterrupt occurs.

        A terminal health check runs periodically. If the terminal becomes
        unavailable, the loop continues running but skips tick polling until
        terminal health returns. This class reports the condition; it does
        not automatically reconnect or make any execution decision.
        """
        if not self._connected:
            raise MT5ConnectionError("run_loop", -1, "not connected")

        interval = self._loop_sleep_s if sleep_s is None else float(sleep_s)
        if interval <= 0:
            raise ValueError("sleep_s must be greater than zero")

        self._stopping = False

        try:
            while not self._stopping:
                if self._check_terminal_health():
                    self._emit_new_ticks()

                time.sleep(interval)

        except KeyboardInterrupt:
            log.info("MT5 tick loop stopped by KeyboardInterrupt")

        finally:
            self._stopping = False

    def stop(self) -> None:
        """Ask `run_loop()` to stop after the current loop iteration."""
        self._stopping = True

    # ══════════════════════════════════════════════════════════
    # Internal helpers
    # ══════════════════════════════════════════════════════════
    def _check_terminal_health(self) -> bool:
        """
        Periodically check whether MT5 terminal/account information remains
        available. Returns True only when the terminal is usable.
        """
        now = time.monotonic()

        if (
            now - self._last_health_check_monotonic
            < self._health_check_every_s
        ):
            return not self._terminal_unavailable_reported

        self._last_health_check_monotonic = now

        state = self.health()
        usable = state["connected"] and state["terminal_connected"]

        if not usable:
            if not self._terminal_unavailable_reported:
                self._terminal_unavailable_reported = True
                log.warning("MT5 terminal is unavailable; tick polling paused")
                self._emit_connection_state("terminal_unavailable", state)
            return False

        # Terminal recovered after being unavailable.
        if self._terminal_unavailable_reported:
            self._terminal_unavailable_reported = False
            log.info("MT5 terminal is available again; tick polling resumed")
        return True

    def _emit_new_ticks(self) -> None:                        # ← RESTORED
        """
        Poll each watched symbol and dispatch one tick event per new tick.

        Deduplication: only symbols whose tick.time_msc has advanced since
        the previous poll emit a callback.
        """
        for symbol in tuple(self._symbols):
            tick = mt5.symbol_info_tick(symbol)
            if tick is None:
                continue

            if self._last_tick_msc.get(symbol) == tick.time_msc:
                continue

            self._last_tick_msc[symbol] = tick.time_msc
            payload = self._tick_payload(tick)

            for callback in list(self._tick_callbacks):
                try:
                    callback(symbol, payload)
                except Exception:
                    name = getattr(callback, "__name__", repr(callback))
                    log.exception("[loop] tick callback %s failed", name)

    def _emit_connection_state(self, kind: str, state: dict) -> None:   # ← RESTORED
        """
        Invoke every registered connection-state callback with (kind, state).

        One callback raising does not block the others. Errors are logged.
        """
        for callback in list(self._connection_callbacks):
            try:
                callback(kind, state)
            except Exception:
                name = getattr(callback, "__name__", repr(callback))
                log.exception("connection-state callback %s failed", name)

    @staticmethod
    def _tick_payload(tick) -> dict:                          # ← RESTORED
        """
        Build the tick dict from an MT5 tick object.

        Payload shape (documented in the module docstring):
            {
                "bid": float, "ask": float, "last": float,
                "volume": float, "time": int, "time_msc": int, "flags": int,
            }
        """
        return {
            "bid":      float(tick.bid),
            "ask":      float(tick.ask),
            "last":     float(tick.last),
            "volume":   float(tick.volume),
            "time":     int(tick.time),
            "time_msc": int(tick.time_msc),
            "flags":    int(tick.flags),
        }