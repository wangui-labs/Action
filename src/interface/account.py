# src/interface/account.py
"""
Account — cached MT5 account state.

This class has no Connection reference. It can be created directly:

    from src.interface.account import Account

    acc = Account()

main.py may register its existing methods directly as tick handlers:

    conn.on_tick(acc.refresh)
    conn.on_tick(acc.print_status)

The tick symbol and tick payload are accepted but ignored because account
equity, margin, and profit are account-wide values. Refreshing is throttled
internally, so a per-tick callback does not call mt5.account_info() per tick.

This module:
    - reads and caches mt5.account_info()
    - reports cache freshness and refresh failures
    - exposes account values through properties
    - prints a compact one-line status display

This module does not:
    - own the MT5 connection
    - place, modify, or cancel orders
    - make risk, strategy, or trade decisions
"""
from __future__ import annotations

import logging
import time
from typing import Optional

import MetaTrader5 as mt5


log = logging.getLogger(__name__)


class Account:
    """
    Cache over mt5.account_info().

    Main-file compatibility is preserved:

        acc = Account()
        conn.on_tick(acc.refresh)
        conn.on_tick(acc.print_status)

        acc.snapshot()
        acc.status_line()

        acc.balance
        acc.equity
        acc.margin
        acc.margin_free
        acc.margin_level
        acc.profit
        acc.currency
        acc.login
        acc.leverage
    """

    def __init__(
        self,
        refresh_interval_s: float = 2.0,
        print_interval_s: float = 5.0,
    ):
        if refresh_interval_s <= 0:
            raise ValueError("refresh_interval_s must be greater than zero")
        if print_interval_s <= 0:
            raise ValueError("print_interval_s must be greater than zero")

        self._snap: dict = {}

        # Monotonic values are used only for internal elapsed-time checks.
        self._last_refresh_monotonic: float = 0.0
        self._last_print_monotonic: float = 0.0

        # Unix time is retained for logs, output, and external analysis.
        self._refreshed_unix: Optional[int] = None

        self._refresh_interval_s: float = float(refresh_interval_s)
        self._print_interval_s: float = float(print_interval_s)

        self._refresh_ok: bool = False
        self._last_error: Optional[str] = None
        self._status_started: bool = False

        # Preserve prior behavior: attempt one immediate synchronous refresh.
        self.refresh(force=True)

    # ══════════════════════════════════════════════════════════
    # Tick handler / refresh
    # ══════════════════════════════════════════════════════════
    def refresh(
        self,
        symbol: Optional[str] = None,
        tick: Optional[dict] = None,
        force: bool = False,
    ) -> None:
        """
        Refresh cached MT5 account information.

        This method accepts `(symbol, tick)` so it can be registered
        directly with `Connection.on_tick()`:

            conn.on_tick(acc.refresh)

        The arguments are intentionally unused because account information
        applies across all symbols. Refreshes are throttled internally.

        If refresh fails, the previous snapshot is preserved. The caller can
        inspect `refresh_ok`, `last_error`, `age_seconds()`, or `is_fresh()`.
        """
        del symbol, tick  # Explicitly unused; retained for tick callback compatibility.

        now_monotonic = time.monotonic()

        if (
            not force
            and self._last_refresh_monotonic > 0
            and (now_monotonic - self._last_refresh_monotonic)
            < self._refresh_interval_s
        ):
            return

        try:
            raw = mt5.account_info()
        except Exception as exc:
            self._refresh_ok = False
            self._last_error = f"account_info exception: {exc}"
            log.exception("MT5 account refresh failed")
            return

        if raw is None:
            code, message = mt5.last_error()
            self._refresh_ok = False
            self._last_error = (
                f"account_info failed [{code}]: "
                f"{message or 'account information unavailable'}"
            )
            log.warning("%s", self._last_error)
            return

        try:
            data = raw._asdict()
        except Exception as exc:
            self._refresh_ok = False
            self._last_error = f"account_info conversion failed: {exc}"
            log.exception("Could not convert MT5 account information to dict")
            return

        balance = float(data.get("balance", 0.0))
        equity = float(data.get("equity", 0.0))
        profit = float(data.get("profit", 0.0))
        margin = float(data.get("margin", 0.0))
        margin_free = float(data.get("margin_free", 0.0))

        margin_level = (
            float(data["margin_level"])
            if data.get("margin_level") not in (None, 0)
            else (equity / margin * 100.0 if margin > 0 else None)
        )

        drawdown_amount = max(0.0, balance - equity)
        drawdown_pct = (
            drawdown_amount / balance * 100.0
            if balance > 0
            else 0.0
        )
        free_margin_pct = (
            margin_free / equity * 100.0
            if equity > 0
            else None
        )

        self._last_refresh_monotonic = now_monotonic
        self._refreshed_unix = int(time.time())
        self._refresh_ok = True
        self._last_error = None

        self._snap = {
            # ── Identity / broker details ──────────────────────
            "login": int(data.get("login", 0)),
            "server": str(data.get("server", "")),
            "name": str(data.get("name", "")),
            "company": str(data.get("company", "")),
            "currency": str(data.get("currency", "")),
            "leverage": int(data.get("leverage", 0)),
            "trade_mode": int(data.get("trade_mode", 0)),

            # ── Trading permissions / state ────────────────────
            "trade_allowed": bool(data.get("trade_allowed", False)),
            "trade_expert": bool(data.get("trade_expert", False)),

            # ── Financial values ───────────────────────────────
            "balance": balance,
            "equity": equity,
            "profit": profit,
            "margin": margin,
            "margin_free": margin_free,
            "margin_level": margin_level,

            # ── Read-only calculations ─────────────────────────
            "drawdown_amount": drawdown_amount,
            "drawdown_pct": drawdown_pct,
            "free_margin_pct": free_margin_pct,

            # ── Cache metadata ─────────────────────────────────
            "refreshed_unix": self._refreshed_unix,
            "refresh_ok": True,
            "last_error": None,
        }

    # ══════════════════════════════════════════════════════════
    # Console status handler
    # ══════════════════════════════════════════════════════════
    def print_status(
        self,
        symbol: Optional[str] = None,
        tick: Optional[dict] = None,
    ) -> None:
        """
        Print the one-line account status at the configured interval.

        This accepts `(symbol, tick)` for direct use as a tick callback:

            conn.on_tick(acc.print_status)
        """
        del symbol, tick  # Explicitly unused; retained for callback compatibility.

        now_monotonic = time.monotonic()

        if (
            self._last_print_monotonic > 0
            and (now_monotonic - self._last_print_monotonic)
            < self._print_interval_s
        ):
            return

        self._last_print_monotonic = now_monotonic

        prefix = "" if self._status_started else "\n"
        self._status_started = True

        timestamp = time.strftime("%H:%M:%S")
        line = f"[{timestamp}] {self.status_line()}"

        print(f"{prefix}\r{line:<140}", end="", flush=True)

    # ══════════════════════════════════════════════════════════
    # Cache health
    # ══════════════════════════════════════════════════════════
    @property
    def refresh_ok(self) -> bool:
        """True only when the most recent refresh succeeded."""
        return self._refresh_ok

    @property
    def last_error(self) -> Optional[str]:
        """Error recorded during the most recent failed refresh, if any."""
        return self._last_error

    @property
    def refreshed_unix(self) -> Optional[int]:
        """Unix time of the most recent successful refresh."""
        return self._refreshed_unix

    def age_seconds(self) -> Optional[float]:
        """
        Seconds since the most recent successful refresh.

        Returns None if this object has never successfully refreshed.
        """
        if self._last_refresh_monotonic <= 0:
            return None

        return max(0.0, time.monotonic() - self._last_refresh_monotonic)

    def is_fresh(self, max_age_s: float = 5.0) -> bool:
        """
        Return True when account data is valid and younger than max_age_s.

        Example:
            if not acc.is_fresh(5.0):
                print("Account cache is unavailable or stale")
        """
        if max_age_s <= 0:
            raise ValueError("max_age_s must be greater than zero")

        age = self.age_seconds()
        return (
            self._refresh_ok
            and age is not None
            and age <= max_age_s
        )

    # ══════════════════════════════════════════════════════════
    # Snapshot
    # ══════════════════════════════════════════════════════════
    def snapshot(self) -> dict:
        """
        Return a copy of the cached account data.

        Cache-health metadata is included even before the first successful
        refresh, so callers can determine whether data is available.
        """
        snapshot = dict(self._snap)

        snapshot.setdefault("refreshed_unix", self._refreshed_unix)
        snapshot.setdefault("refresh_ok", self._refresh_ok)
        snapshot.setdefault("last_error", self._last_error)

        return snapshot

    # ══════════════════════════════════════════════════════════
    # Existing read properties
    # ══════════════════════════════════════════════════════════
    @property
    def login(self) -> int:
        return int(self._snap.get("login", 0))

    @property
    def balance(self) -> float:
        return float(self._snap.get("balance", 0.0))

    @property
    def equity(self) -> float:
        return float(self._snap.get("equity", 0.0))

    @property
    def margin(self) -> float:
        return float(self._snap.get("margin", 0.0))

    @property
    def margin_free(self) -> float:
        return float(self._snap.get("margin_free", 0.0))

    @property
    def margin_level(self) -> Optional[float]:
        value = self._snap.get("margin_level")
        return None if value is None else float(value)

    @property
    def profit(self) -> float:
        return float(self._snap.get("profit", 0.0))

    @property
    def currency(self) -> str:
        return str(self._snap.get("currency", ""))

    @property
    def leverage(self) -> int:
        return int(self._snap.get("leverage", 0))

    # ══════════════════════════════════════════════════════════
    # New account / broker status properties
    # ══════════════════════════════════════════════════════════
    @property
    def server(self) -> str:
        return str(self._snap.get("server", ""))

    @property
    def name(self) -> str:
        return str(self._snap.get("name", ""))

    @property
    def company(self) -> str:
        return str(self._snap.get("company", ""))

    @property
    def trade_mode(self) -> int:
        return int(self._snap.get("trade_mode", 0))

    @property
    def trade_allowed(self) -> bool:
        return bool(self._snap.get("trade_allowed", False))

    @property
    def trade_expert(self) -> bool:
        return bool(self._snap.get("trade_expert", False))

    # ══════════════════════════════════════════════════════════
    # New calculated account observations
    # ══════════════════════════════════════════════════════════
    @property
    def drawdown_amount(self) -> float:
        """
        Current floating drawdown amount.

        This is balance minus equity when equity is below balance.
        """
        return float(self._snap.get("drawdown_amount", 0.0))

    @property
    def drawdown_pct(self) -> float:
        """
        Current floating drawdown percentage.

        Example:
            balance = 10,000
            equity = 9,700
            drawdown_pct = 3.0
        """
        return float(self._snap.get("drawdown_pct", 0.0))

    @property
    def free_margin_pct(self) -> Optional[float]:
        """
        Free margin as a percentage of current equity.

        Returns None if equity is zero or unavailable.
        """
        value = self._snap.get("free_margin_pct")
        return None if value is None else float(value)

    # ══════════════════════════════════════════════════════════
    # Display
    # ══════════════════════════════════════════════════════════
    def status_line(self) -> str:
        """
        Return a compact account-status line.

        Existing calls remain valid:

            print(acc.status_line())
        """
        margin_level_text = (
            f"{self.margin_level:.1f}"
            if self.margin_level is not None
            else "—"
        )

        free_margin_pct_text = (
            f"{self.free_margin_pct:.1f}%"
            if self.free_margin_pct is not None
            else "—"
        )

        freshness = self.age_seconds()
        freshness_text = (
            f"{freshness:.1f}s"
            if freshness is not None
            else "—"
        )

        refresh_text = "ok" if self.refresh_ok else "stale"

        return (
            f"bal={self.balance:.2f}  "
            f"eq={self.equity:.2f}  "
            f"pnl={self.profit:+.2f}  "
            f"dd={self.drawdown_pct:.2f}%  "
            f"margin={self.margin:.2f}  "
            f"free={self.margin_free:.2f}({free_margin_pct_text})  "
            f"lvl={margin_level_text}  "
            f"trade={self.trade_allowed}  "
            f"cache={refresh_text}/{freshness_text}  "
            f"{self.currency}"
        )


__all__ = ["Account"]
