"""Integration of the Hawkes event process and aggregate order book."""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from hawkeslob.book import LimitOrderBook
from hawkeslob.config import BookConfig, HawkesParameters, SimulationConfig
from hawkeslob.events import BookEvent, EVENT_NAMES, EventType
from hawkeslob.hawkes import ExponentialHawkesState
from hawkeslob.metrics import event_summary


def default_hawkes_parameters() -> HawkesParameters:
    """Return a stable six-type example parameterization."""
    baseline = np.asarray([0.35, 0.35, 0.25, 0.25, 0.18, 0.18], dtype=float)
    branching = np.asarray(
        [
            [0.16, 0.02, 0.03, 0.01, 0.03, 0.01],
            [0.02, 0.16, 0.01, 0.03, 0.01, 0.03],
            [0.04, 0.01, 0.12, 0.02, 0.02, 0.01],
            [0.01, 0.04, 0.02, 0.12, 0.01, 0.02],
            [0.04, 0.01, 0.02, 0.01, 0.10, 0.01],
            [0.01, 0.04, 0.01, 0.02, 0.01, 0.10],
        ],
        dtype=float,
    )
    return HawkesParameters(baseline=baseline, branching=branching, decay=2.0)


@dataclass
class SimulationResult:
    events: list[BookEvent]
    horizon: float
    seed: int
    parameters: HawkesParameters
    final_book: LimitOrderBook

    def summary(self) -> dict[str, object]:
        counts = Counter(event.event_type.label for event in self.events)
        spreads = [
            event.spread_after for event in self.events
            if event.spread_after is not None
        ]
        mids = [event.mid_after for event in self.events]

        return {
            "horizon": float(self.horizon),
            "seed": int(self.seed),
            **event_summary(self.events),
            "event_counts": {
                name: int(counts.get(name, 0)) for name in EVENT_NAMES
            },
            "mean_spread_after": float(np.mean(spreads)) if spreads else None,
            "max_spread_after": int(max(spreads)) if spreads else None,
            "mid_price_change": float(mids[-1] - mids[0]) if len(mids) >= 2 else 0.0,
            "final_book": self.final_book.snapshot(),
            "branching_spectral_radius": self.parameters.spectral_radius,
        }


def simulate(
    parameters: HawkesParameters | None = None,
    book_config: BookConfig | None = None,
    simulation_config: SimulationConfig | None = None,
) -> SimulationResult:
    """Simulate a book until the configured horizon or event limit."""
    parameters = parameters or default_hawkes_parameters()
    book_config = book_config or BookConfig()
    simulation_config = simulation_config or SimulationConfig()

    if parameters.n_types != len(EVENT_NAMES):
        raise ValueError(f"the book simulator requires {len(EVENT_NAMES)} event types")

    rng = np.random.default_rng(simulation_config.seed)
    state = ExponentialHawkesState(parameters)
    book = LimitOrderBook(book_config)
    events: list[BookEvent] = []

    while len(events) < simulation_config.max_events:
        next_event = state.next_event(
            simulation_config.horizon,
            book.feasible_mask(),
            rng,
        )
        if next_event is None:
            break

        event_time, event_index = next_event
        event_type = EventType(event_index)
        quantity = int(rng.integers(1, book_config.max_order_size + 1))
        offset = min(
            int(rng.geometric(book_config.limit_offset_geometric_p) - 1),
            book_config.depth_levels - 1,
        )
        events.append(
            book.apply(
                time=event_time,
                event_type=event_type,
                requested_quantity=quantity,
                rng=rng,
                offset=offset,
            )
        )

    return SimulationResult(
        events=events,
        horizon=simulation_config.horizon,
        seed=simulation_config.seed,
        parameters=parameters,
        final_book=book,
    )
