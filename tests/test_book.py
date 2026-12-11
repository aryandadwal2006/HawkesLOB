import numpy as np
import pytest

from hawkeslob.book import LimitOrderBook
from hawkeslob.config import BookConfig
from hawkeslob.events import EventType


def test_initial_book_is_uncrossed():
    book = LimitOrderBook(BookConfig(depth_levels=4, initial_level_volume=10))
    assert book.best_bid == -1
    assert book.best_ask == 1
    assert book.spread == 2
    assert book.best_bid < book.best_ask


def test_limit_order_adds_quantity_at_selected_level():
    book = LimitOrderBook(BookConfig(depth_levels=3, initial_level_volume=10))
    event = book.apply(
        0.1, EventType.LIMIT_BID, 4, np.random.default_rng(1), offset=0
    )
    assert event.quantity == 4
    assert book.bids[-1] == 14
    assert book.best_bid < book.best_ask


def test_market_order_sweeps_multiple_levels():
    book = LimitOrderBook(BookConfig(depth_levels=3, initial_level_volume=5))
    event = book.apply(
        0.1, EventType.MARKET_BUY, 8, np.random.default_rng(1)
    )
    assert event.quantity == 8
    assert event.price == pytest.approx((5 * 1 + 3 * 2) / 8)
    assert book.asks[2] == 2
    assert book.best_ask == 2


def test_cancel_reduces_existing_volume():
    book = LimitOrderBook(BookConfig(depth_levels=3, initial_level_volume=10))
    event = book.apply(
        0.1, EventType.CANCEL_BID, 3, np.random.default_rng(2)
    )
    assert event.quantity == 3
    assert sum(book.bids.values()) == 27


def test_infeasible_market_order_is_rejected():
    book = LimitOrderBook(BookConfig(depth_levels=1, initial_level_volume=1))
    book.apply(0.1, EventType.MARKET_BUY, 1, np.random.default_rng(1))
    with pytest.raises(ValueError, match="infeasible"):
        book.apply(0.2, EventType.MARKET_BUY, 1, np.random.default_rng(1))


def test_limit_orders_do_not_cross_when_one_side_is_empty():
    book = LimitOrderBook(BookConfig(depth_levels=1, initial_level_volume=1))
    book.apply(0.1, EventType.MARKET_BUY, 1, np.random.default_rng(1))
    book.apply(0.2, EventType.LIMIT_ASK, 2, np.random.default_rng(2))
    book.apply(0.3, EventType.LIMIT_BID, 2, np.random.default_rng(3))
    assert book.best_bid < book.best_ask
