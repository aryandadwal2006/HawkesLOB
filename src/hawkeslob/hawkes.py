"""Multivariate exponential Hawkes process and Ogata thinning."""

import numpy as np
from numpy.random import Generator

from hawkeslob.config import HawkesParameters


class ExponentialHawkesState:
    """Online state for an exponential-kernel multivariate Hawkes process.

    lambda(t) = mu + A @ (beta * h(t)), where h_j(t) is the exponentially
    decayed count of past events of type j.

    Between accepted events, excitation decays. Therefore the current active
    total intensity is an upper bound until the next accepted event.
    """

    def __init__(self, parameters: HawkesParameters) -> None:
        self.parameters = parameters
        self.history = np.zeros(parameters.n_types, dtype=float)
        self.current_time = 0.0

    @property
    def intensity(self) -> np.ndarray:
        beta = self.parameters.decay
        return self.parameters.baseline + self.parameters.branching @ (
            beta * self.history
        )

    def advance(self, dt: float) -> None:
        if not np.isfinite(dt) or dt < 0.0:
            raise ValueError("dt must be finite and non-negative")
        self.history *= np.exp(-self.parameters.decay * dt)
        self.current_time += dt

    def trigger(self, event_type: int) -> None:
        if not 0 <= int(event_type) < self.parameters.n_types:
            raise ValueError("event_type is outside the model dimension")
        self.history[int(event_type)] += 1.0

    def next_event(
        self,
        end_time: float,
        active: np.ndarray,
        rng: Generator,
    ) -> tuple[float, int] | None:
        """Return the next accepted event before end_time.

        Event types disabled by the current book state have zero effective
        intensity. Rejected thinning candidates do not excite the process.
        """
        mask = np.asarray(active, dtype=bool)
        if mask.shape != (self.parameters.n_types,):
            raise ValueError("active mask has the wrong shape")
        if not np.isfinite(end_time) or end_time < self.current_time:
            raise ValueError("end_time must not precede current_time")

        while self.current_time < end_time:
            rates = self.intensity.copy()
            rates[~mask] = 0.0
            upper_bound = float(rates.sum())

            if upper_bound <= 0.0:
                self.advance(end_time - self.current_time)
                return None

            wait = float(rng.exponential(1.0 / upper_bound))
            remaining = end_time - self.current_time
            if wait >= remaining:
                self.advance(remaining)
                return None

            self.advance(wait)
            candidate_rates = self.intensity.copy()
            candidate_rates[~mask] = 0.0
            candidate_total = float(candidate_rates.sum())

            if candidate_total <= 0.0:
                continue

            if rng.random() * upper_bound <= candidate_total:
                probabilities = candidate_rates / candidate_total
                event_type = int(rng.choice(self.parameters.n_types, p=probabilities))
                self.trigger(event_type)
                return self.current_time, event_type

        return None


def simulate_hawkes_events(
    parameters: HawkesParameters,
    horizon: float,
    rng: Generator,
    max_events: int = 1_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate an unconstrained marked Hawkes process."""
    if not np.isfinite(horizon) or horizon <= 0.0:
        raise ValueError("horizon must be finite and strictly positive")
    if max_events < 1:
        raise ValueError("max_events must be positive")

    state = ExponentialHawkesState(parameters)
    active = np.ones(parameters.n_types, dtype=bool)
    times: list[float] = []
    marks: list[int] = []

    while len(times) < max_events:
        result = state.next_event(horizon, active, rng)
        if result is None:
            break
        time, event_type = result
        times.append(time)
        marks.append(event_type)

    return np.asarray(times, dtype=float), np.asarray(marks, dtype=np.int64)
