"""Event definitions and serializable event records."""

from dataclasses import asdict, dataclass
from enum import IntEnum
from typing import Any


class EventType(IntEnum):
    LIMIT_BID = 0
    LIMIT_ASK = 1
    MARKET_BUY = 2
    MARKET_SELL = 3
    CANCEL_BID = 4
    CANCEL_ASK = 5

    @property
    def label(self) -> str:
        return self.name.lower()


EVENT_TYPES = tuple(EventType)
EVENT_NAMES = tuple(event.label for event in EVENT_TYPES)
EVENT_TYPE_TO_INDEX = {name: int(event) for event, name in zip(EVENT_TYPES, EVENT_NAMES)}


@dataclass(frozen=True)
class BookEvent:
    time: float
    event_type: EventType
    requested_quantity: int
    quantity: int
    price: float | None
    best_bid_before: int | None
    best_ask_before: int | None
    best_bid_after: int | None
    best_ask_after: int | None
    mid_before: float
    mid_after: float
    spread_before: int | None
    spread_after: int | None

    def as_dict(self) -> dict[str, Any]:
        row = asdict(self)
        row["event_type"] = self.event_type.label
        return row
