# src/interface/order.py
"""
order.py — MT5 execution interface.

This module does not contain strategy or analysis logic.

It does not decide:
    - whether to trade;
    - buy versus sell;
    - entry price;
    - stop loss;
    - take profit;
    - position size;
    - whether a consolidation is valid.

The caller (normally main.py after analysis is complete) provides those
decisions. This module only builds and sends MT5 order requests.

Supported actions:
    - market buy / market sell
    - buy limit / sell limit
    - buy stop / sell stop
    - buy stop limit / sell stop limit
    - cancel pending order
    - modify position stop loss / take profit
    - close an open position

All methods return MT5's raw OrderSendResult.
"""
from __future__ import annotations

from typing import Optional

import MetaTrader5 as mt5


class Order:
    """
    Small MT5 execution interface.

    This class is intentionally independent from analysis, fractals,
    consolidations, and signals. It should be called only after the
    caller has made a final trading decision.
    """

    def send(self, request: dict):
        """
        Send a complete MT5 request without modifying it.

        Use this if the caller already built the full request dictionary.
        Returns the raw MT5 OrderSendResult.
        """
        return mt5.order_send(request)

    def cancel(self, ticket: int):
        """
        Cancel one pending order.

        `ticket` is the pending order ticket, not a position ticket.
        Returns the raw MT5 OrderSendResult.
        """
        return self.send({
            "action": mt5.TRADE_ACTION_REMOVE,
            "order": int(ticket),
        })

    # ── Pending breakout orders ────────────────────────────────
    def buy_stop(
        self,
        *,
        symbol: str,
        volume: float,
        price: float,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        deviation: int = 20,
        magic: int = 0,
        comment: str = "",
        expiration: Optional[int] = None,
    ):
        """
        Place a pending buy-stop order.

        A buy stop is normally placed above current price. If price
        reaches `price`, MT5 attempts to open a buy position.
        """
        return self.send(self._pending_request(
            order_type=mt5.ORDER_TYPE_BUY_STOP,
            symbol=symbol,
            volume=volume,
            price=price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            deviation=deviation,
            magic=magic,
            comment=comment,
            expiration=expiration,
        ))

    def sell_stop(
        self,
        *,
        symbol: str,
        volume: float,
        price: float,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        deviation: int = 20,
        magic: int = 0,
        comment: str = "",
        expiration: Optional[int] = None,
    ):
        """
        Place a pending sell-stop order.

        A sell stop is normally placed below current price. If price
        reaches `price`, MT5 attempts to open a sell position.
        """
        return self.send(self._pending_request(
            order_type=mt5.ORDER_TYPE_SELL_STOP,
            symbol=symbol,
            volume=volume,
            price=price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            deviation=deviation,
            magic=magic,
            comment=comment,
            expiration=expiration,
        ))

    def buy_limit(
        self,
        *,
        symbol: str,
        volume: float,
        price: float,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        deviation: int = 20,
        magic: int = 0,
        comment: str = "",
        expiration: Optional[int] = None,
    ):
        """Place a pending buy-limit order."""
        return self.send(self._pending_request(
            order_type=mt5.ORDER_TYPE_BUY_LIMIT,
            symbol=symbol,
            volume=volume,
            price=price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            deviation=deviation,
            magic=magic,
            comment=comment,
            expiration=expiration,
        ))

    def sell_limit(
        self,
        *,
        symbol: str,
        volume: float,
        price: float,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        deviation: int = 20,
        magic: int = 0,
        comment: str = "",
        expiration: Optional[int] = None,
    ):
        """Place a pending sell-limit order."""
        return self.send(self._pending_request(
            order_type=mt5.ORDER_TYPE_SELL_LIMIT,
            symbol=symbol,
            volume=volume,
            price=price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            deviation=deviation,
            magic=magic,
            comment=comment,
            expiration=expiration,
        ))

    # ── Market orders ──────────────────────────────────────────
    def buy_market(
        self,
        *,
        symbol: str,
        volume: float,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        deviation: int = 20,
        magic: int = 0,
        comment: str = "",
    ):
        """
        Send a market buy request.

        Price is left as 0.0 so MT5 uses the available market price.
        """
        return self.send(self._market_request(
            order_type=mt5.ORDER_TYPE_BUY,
            symbol=symbol,
            volume=volume,
            stop_loss=stop_loss,
            take_profit=take_profit,
            deviation=deviation,
            magic=magic,
            comment=comment,
        ))

    def sell_market(
        self,
        *,
        symbol: str,
        volume: float,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        deviation: int = 20,
        magic: int = 0,
        comment: str = "",
    ):
        """Send a market sell request."""
        return self.send(self._market_request(
            order_type=mt5.ORDER_TYPE_SELL,
            symbol=symbol,
            volume=volume,
            stop_loss=stop_loss,
            take_profit=take_profit,
            deviation=deviation,
            magic=magic,
            comment=comment,
        ))

    # ── Position management ────────────────────────────────────
    def modify_position_stops(
        self,
        *,
        position_ticket: int,
        symbol: str,
        stop_loss: float = 0.0,
        take_profit: float = 0.0,
    ):
        """
        Modify stop-loss and/or take-profit for an existing position.

        Use 0.0 only if your MT5/broker convention allows clearing that
        stop level. Confirm broker behavior before using it live.
        """
        return self.send({
            "action": mt5.TRADE_ACTION_SLTP,
            "position": int(position_ticket),
            "symbol": symbol,
            "sl": float(stop_loss),
            "tp": float(take_profit),
        })

    def close_position(
        self,
        *,
        position_ticket: int,
        symbol: str,
        volume: float,
        side: str,
        deviation: int = 20,
        magic: int = 0,
        comment: str = "",
    ):
        """
        Close an open position at market price.

        `side` is the current position side:
            "buy"  -> close with a sell order
            "sell" -> close with a buy order

        The caller supplies the position ticket and quantity.
        """
        if side == "buy":
            close_type = mt5.ORDER_TYPE_SELL
        elif side == "sell":
            close_type = mt5.ORDER_TYPE_BUY
        else:
            raise ValueError("side must be 'buy' or 'sell'")

        return self.send({
            "action": mt5.TRADE_ACTION_DEAL,
            "position": int(position_ticket),
            "symbol": symbol,
            "volume": float(volume),
            "type": close_type,
            "price": 0.0,
            "deviation": int(deviation),
            "magic": int(magic),
            "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        })

    # ── Request builders ───────────────────────────────────────
    @staticmethod
    def _pending_request(
        *,
        order_type: int,
        symbol: str,
        volume: float,
        price: float,
        stop_loss: Optional[float],
        take_profit: Optional[float],
        deviation: int,
        magic: int,
        comment: str,
        expiration: Optional[int],
    ) -> dict:
        """
        Build a pending-order request.

        `expiration`, when supplied, must be a Unix timestamp.
        """
        request = {
            "action": mt5.TRADE_ACTION_PENDING,
            "symbol": symbol,
            "volume": float(volume),
            "type": order_type,
            "price": float(price),
            "sl": 0.0 if stop_loss is None else float(stop_loss),
            "tp": 0.0 if take_profit is None else float(take_profit),
            "deviation": int(deviation),
            "magic": int(magic),
            "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_RETURN,
        }

        if expiration is not None:
            request["type_time"] = mt5.ORDER_TIME_SPECIFIED
            request["expiration"] = int(expiration)

        return request

    @staticmethod
    def _market_request(
        *,
        order_type: int,
        symbol: str,
        volume: float,
        stop_loss: Optional[float],
        take_profit: Optional[float],
        deviation: int,
        magic: int,
        comment: str,
    ) -> dict:
        """Build a market-order request."""
        return {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": float(volume),
            "type": order_type,
            "price": 0.0,
            "sl": 0.0 if stop_loss is None else float(stop_loss),
            "tp": 0.0 if take_profit is None else float(take_profit),
            "deviation": int(deviation),
            "magic": int(magic),
            "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }


__all__ = ["Order"]
