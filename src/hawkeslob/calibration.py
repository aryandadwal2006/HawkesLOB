"""Fixed-decay maximum-likelihood estimation for exponential Hawkes models."""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import minimize

from hawkeslob.config import HawkesParameters


@dataclass(frozen=True)
class HawkesFit:
    baseline: np.ndarray
    branching: np.ndarray
    decay: float
    negative_log_likelihood: float
    success: bool
    message: str
    iterations: int

    @property
    def spectral_radius(self) -> float:
        return float(np.max(np.abs(np.linalg.eigvals(self.branching))))

    def as_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["baseline"] = self.baseline.tolist()
        result["branching"] = self.branching.tolist()
        result["spectral_radius"] = self.spectral_radius
        return result


def _check_sequence(
    times: np.ndarray,
    marks: np.ndarray,
    horizon: float,
    n_types: int,
) -> tuple[np.ndarray, np.ndarray]:
    times = np.asarray(times, dtype=float)
    marks = np.asarray(marks, dtype=np.int64)
    if times.ndim != 1 or marks.ndim != 1 or times.size != marks.size:
        raise ValueError("times and marks must be one-dimensional arrays of equal length")
    if not np.isfinite(horizon) or horizon <= 0.0:
        raise ValueError("horizon must be finite and positive")
    if times.size == 0:
        raise ValueError("at least one event is required")
    if not np.all(np.isfinite(times)) or np.any(times < 0.0) or np.any(times > horizon):
        raise ValueError("event times must lie inside [0, horizon]")
    if np.any(np.diff(times) < 0.0):
        raise ValueError("event times must be sorted")
    if np.any(marks < 0) or np.any(marks >= n_types):
        raise ValueError("event marks are outside the model dimension")
    return times, marks


def negative_log_likelihood(
    times: np.ndarray,
    marks: np.ndarray,
    horizon: float,
    parameters: HawkesParameters,
) -> float:
    """Evaluate the exact point-process negative log likelihood."""
    times, marks = _check_sequence(times, marks, horizon, parameters.n_types)
    history = np.zeros(parameters.n_types, dtype=float)
    last_time = 0.0
    log_likelihood = 0.0
    beta = parameters.decay

    for event_time, mark in zip(times, marks):
        dt = float(event_time - last_time)
        history *= np.exp(-beta * dt)
        intensity = parameters.baseline + parameters.branching @ (beta * history)
        event_intensity = float(intensity[int(mark)])
        if event_intensity <= 0.0 or not np.isfinite(event_intensity):
            return float("inf")
        log_likelihood += np.log(event_intensity)
        history[int(mark)] += 1.0
        last_time = float(event_time)

    remaining_exposure = np.bincount(
        marks,
        weights=1.0 - np.exp(-beta * (horizon - times)),
        minlength=parameters.n_types,
    )
    compensator = (
        float(parameters.baseline.sum()) * horizon
        + float(np.dot(parameters.branching.sum(axis=0), remaining_exposure))
    )
    return float(compensator - log_likelihood)


def _stable_branching(raw: np.ndarray) -> np.ndarray:
    """Map any nonnegative matrix to a stable nonnegative branching matrix."""
    radius = float(np.max(np.abs(np.linalg.eigvals(raw))))
    return raw / (1.0 + radius)


def fit_hawkes(
    times: np.ndarray,
    marks: np.ndarray,
    horizon: float,
    n_types: int,
    decay: float,
    max_iterations: int = 1_000,
) -> HawkesFit:
    """Fit baseline rates and a stable branching matrix with fixed decay.

    A = B / (1 + spectral_radius(B)) guarantees spectral_radius(A) < 1
    for every nonnegative optimization variable B.
    """
    if n_types < 1:
        raise ValueError("n_types must be positive")
    if not np.isfinite(decay) or decay <= 0.0:
        raise ValueError("decay must be finite and positive")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")

    times, marks = _check_sequence(times, marks, horizon, n_types)
    counts = np.bincount(marks, minlength=n_types).astype(float)
    initial_baseline = np.maximum(counts / horizon * 0.8, 1e-4)
    raw_initial = np.full((n_types, n_types), 0.025, dtype=float)
    np.fill_diagonal(raw_initial, 0.06)
    initial = np.concatenate([np.log(initial_baseline), raw_initial.ravel()])
    bounds = [(-12.0, 8.0)] * n_types + [(0.0, 20.0)] * (n_types * n_types)

    def unpack(vector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        baseline = np.exp(vector[:n_types])
        raw = vector[n_types:].reshape(n_types, n_types)
        return baseline, _stable_branching(raw)

    def objective(vector: np.ndarray) -> float:
        baseline, branching = unpack(vector)
        parameters = HawkesParameters(baseline, branching, decay)
        return negative_log_likelihood(times, marks, horizon, parameters)

    result = minimize(
        objective,
        initial,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": max_iterations, "ftol": 1e-10},
    )
    baseline, branching = unpack(result.x)

    return HawkesFit(
        baseline=baseline,
        branching=branching,
        decay=float(decay),
        negative_log_likelihood=float(result.fun),
        success=bool(result.success),
        message=str(result.message),
        iterations=int(result.nit),
    )
