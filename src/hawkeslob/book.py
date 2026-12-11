"""Aggregate price-level limit order book used by the simulator."""

from __future__ import annotations

import math

import numpy as np
from numpy.random import Generator

from hawkeslob.config import BookConfig
from hawkeslob.events import BookEvent, EventType


class LimitOrderBook:
    """A minimal integer-tick book with market sweeps and cancellations.

    Quantity is aggregated by price. Individual order IDs and FIFO position
    are intentionally outside this model.
    """

    def __init__(self, config: BookConfig | None = None) -> None:
        self.config = config or BookConfig()
        volume = self.config.initial_level_volume
        depth = self.config.depth_levels
        self.bids: dict[int, int] = {-level: volume for level in range(1, depth + 1)}
        self.asks: dict[int, int] = {level: volume for level in range(1, depth + 1)}
        self.reference_price = 0.0
        self._assert_invariants()

    @property
    def best_bid(self) -> int | None:
        return max(self.bids) if self.bids else None

    @property
    def best_ask(self) -> int | None:
        return min(self.asks) if self.asks else None

    @property
    def mid_price(self) -> float:
        bid, ask = self.best_bid, self.best_ask
        if bid is not None and ask is not None:
            return 0.5 * (bid + ask)
        return float(self.reference_price)

    @property
    def spread(self) -> int | None:
        bid, ask = self.best_bid, self.best_ask
        if bid is None or ask is None:
            return None
        return ask - bid

    def snapshot(self) -> dict[str, int | float | None]:
        return {
            "best_bid": self.best_bid,
            "best_ask": self.best_ask,
            "mid_price": self.mid_price,
            "spread": self.spread,
        }

    def feasible_mask(self) -> np.ndarray:
        return np.asarray(
            [True, True, bool(self.asks), bool(self.bids), bool(self.bids), bool(self.asks)],
            dtype=bool,
        )

    def can_apply(self, event_type: EventType) -> bool:
        if event_type in (EventType.LIMIT_BID, EventType.LIMIT_ASK):
            return True
        if event_type in (EventType.MARKET_BUY, EventType.CANCEL_ASK):
            return bool(self.asks)
        if event_type in (EventType.MARKET_SELL, EventType.CANCEL_BID):
            return bool(self.bids)
        return False

    def apply(
        self,
        time: float,
        event_type: EventType,
        requested_quantity: int,
        rng: Generator,
        offset: int = 0,
    ) -> BookEvent:
        if requested_quantity < 1:
            raise ValueError("requested_quantity must be positive")
        if offset < 0:
            raise ValueError("offset must be non-negative")
        if not self.can_apply(event_type):
            raise ValueError(f"event {event_type.label} is infeasible in the current book")

        before = self.snapshot()
        price: float
        quantity: int

        if event_type == EventType.LIMIT_BID:
            price = float(self._limit_price("bid", offset))
            quantity = requested_quantity
            level = int(price)
            self.bids[level] = self.bids.get(level, 0) + quantity
        elif event_type == EventType.LIMIT_ASK:
            price = float(self._limit_price("ask", offset))
            quantity = requested_quantity
            level = int(price)
            self.asks[level] = self.asks.get(level, 0) + quantity
        elif event_type == EventType.MARKET_BUY:
            quantity, price = self._sweep("ask", requested_quantity)
        elif event_type == EventType.MARKET_SELL:
            quantity, price = self._sweep("bid", requested_quantity)
        elif event_type == EventType.CANCEL_BID:
            quantity, price = self._cancel("bid", requested_quantity, rng)
        elif event_type == EventType.CANCEL_ASK:
            quantity, price = self._cancel("ask", requested_quantity, rng)
        else:
            raise ValueError(f"unsupported event type: {event_type}")

        if quantity < 1:
            raise RuntimeError("a feasible book event must change positive quantity")

        if event_type in (EventType.MARKET_BUY, EventType.MARKET_SELL):
            self.reference_price = float(price)
        elif self.best_bid is not None and self.best_ask is not None:
            self.reference_price = 0.5 * (self.best_bid + self.best_ask)

        self._assert_invariants()
        after = self.snapshot()

        return BookEvent(
            time=float(time),
            event_type=event_type,
            requested_quantity=int(requested_quantity),
            quantity=int(quantity),
            price=float(price),
            best_bid_before=before["best_bid"],
            best_ask_before=before["best_ask"],
            best_bid_after=after["best_bid"],
            best_ask_after=after["best_ask"],
            mid_before=float(before["mid_price"]),
            mid_after=float(after["mid_price"]),
            spread_before=before["spread"],
            spread_after=after["spread"],
        )

    def _limit_price(self, side: str, offset: int) -> int:
        if side == "bid":
            if self.bids:
                return int(self.best_bid) - offset
            if self.asks:
                return int(self.best_ask) - 1 - offset
            return math.floor(self.reference_price) - 1 - offset

        if self.asks:
            return int(self.best_ask) + offset
        if self.bids:
            return int(self.best_bid) + 1 + offset
        return math.ceil(self.reference_price) + 1 + offset

    def _sweep(self, side: str, requested_quantity: int) -> tuple[int, float]:
        levels = self.asks if side == "ask" else self.bids
        prices = sorted(levels) if side == "ask" else sorted(levels, reverse=True)
        remaining = requested_quantity
        filled = 0
        notional = 0.0

        for price in prices:
            if remaining == 0:
                break
            take = min(levels[price], remaining)
            levels[price] -= take
            remaining -= take
            filled += take
            notional += price * take
            if levels[price] == 0:
                del levels[price]

        if filled == 0:
            raise RuntimeError("market order could not execute")
        return filled, notional / filled

    def _cancel(
        self,
        side: str,
        requested_quantity: int,
        rng: Generator,
    ) -> tuple[int, float]:
        levels = self.bids if side == "bid" else self.asks
        prices = np.asarray(sorted(levels), dtype=int)
        volumes = np.asarray([levels[int(price)] for price in prices], dtype=float)
        selected = int(rng.choice(prices, p=volumes / volumes.sum()))
        cancelled = min(requested_quantity, levels[selected])
        levels[selected] -= cancelled
        if levels[selected] == 0:
            del levels[selected]
        return cancelled, float(selected)

    def _assert_invariants(self) -> None:
        if any(quantity <= 0 for quantity in self.asks.values()):
            raise AssertionError("ask quantities must be positive")
        if any(quantity <= 0 for quantity in self.bids.values()):
            raise AssertionError("bid quantities must be positive")
        if self.bids and self.asks and max(self.bids) >= min(self.asks):
            raise AssertionError("book is crossed or locked")
        if not np.isfinite(self.reference_price):
            raise AssertionError("reference price must be finite")
