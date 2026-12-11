"""Descriptive statistics for synthetic book simulations."""

from collections import Counter
from typing import Iterable

import numpy as np

from hawkeslob.events import BookEvent, EVENT_NAMES


def event_summary(events: Iterable[BookEvent]) -> dict[str, object]:
    rows = list(events)
    counts = Counter(row.event_type.label for row in rows)
    spreads = [row.spread_after for row in rows if row.spread_after is not None]
    mids = [row.mid_after for row in rows]

    return {
        "event_count": len(rows),
        "event_counts": {name: int(counts.get(name, 0)) for name in EVENT_NAMES},
        "mean_event_quantity": (
            float(np.mean([row.quantity for row in rows])) if rows else 0.0
        ),
        "mean_spread": float(np.mean(spreads)) if spreads else None,
        "spread_observations": len(spreads),
        "mid_price_change": float(mids[-1] - mids[0]) if len(mids) >= 2 else 0.0,
    }
