"""Goodness-of-fit diagnostics for fitted Hawkes processes."""

import numpy as np
from scipy.stats import kstest

from hawkeslob.config import HawkesParameters


def time_rescaled_intervals(
    times: np.ndarray,
    marks: np.ndarray,
    parameters: HawkesParameters,
) -> np.ndarray:
    """Return integrated total intensities between consecutive events.

    Under a correctly specified simple point process, these values should
    behave as independent unit-rate exponential random variables. Apply this
    diagnostic to an unconstrained marked Hawkes sequence, not directly to
    the book process after state-dependent event masking.
    """
    times = np.asarray(times, dtype=float)
    marks = np.asarray(marks, dtype=np.int64)
    if times.ndim != 1 or marks.ndim != 1 or times.size != marks.size:
        raise ValueError("times and marks must be one-dimensional arrays of equal length")
    if np.any(~np.isfinite(times)) or np.any(np.diff(times) < 0.0) or np.any(times < 0.0):
        raise ValueError("times must be finite, non-negative, and sorted")
    if np.any(marks < 0) or np.any(marks >= parameters.n_types):
        raise ValueError("marks are outside the model dimension")

    history = np.zeros(parameters.n_types, dtype=float)
    intervals = np.empty(times.size, dtype=float)
    previous_time = 0.0
    source_excitation = parameters.branching.sum(axis=0)

    for index, (event_time, mark) in enumerate(zip(times, marks)):
        dt = float(event_time - previous_time)
        decay_factor = np.exp(-parameters.decay * dt)
        excitation_integral = float(
            np.dot(source_excitation, history) * (1.0 - decay_factor)
        )
        intervals[index] = float(
            parameters.baseline.sum() * dt + excitation_integral
        )
        history *= decay_factor
        history[int(mark)] += 1.0
        previous_time = float(event_time)

    return intervals


def exponential_ks_test(rescaled: np.ndarray) -> dict[str, float | int]:
    """Compare rescaled intervals with Exp(1) using a one-sample KS test."""
    values = np.asarray(rescaled, dtype=float)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("at least two rescaled intervals are required")
    if np.any(~np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("rescaled intervals must be finite and non-negative")

    result = kstest(values, "expon")
    return {
        "sample_size": int(values.size),
        "mean": float(values.mean()),
        "variance": float(values.var(ddof=1)),
        "ks_statistic": float(result.statistic),
        "ks_pvalue": float(result.pvalue),
    }
