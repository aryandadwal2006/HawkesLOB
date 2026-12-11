"""Validated model and simulation configuration."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HawkesParameters:
    """Parameters of a multivariate exponential Hawkes process.

    A[i, j] is the integrated excitation of target type i caused by one
    event of source type j. All event types share the same decay rate.
    """

    baseline: np.ndarray
    branching: np.ndarray
    decay: float

    def __post_init__(self) -> None:
        baseline = np.asarray(self.baseline, dtype=float).copy()
        branching = np.asarray(self.branching, dtype=float).copy()

        if baseline.ndim != 1 or baseline.size == 0:
            raise ValueError("baseline must be a non-empty one-dimensional array")
        if branching.shape != (baseline.size, baseline.size):
            raise ValueError("branching must have shape (n_types, n_types)")
        if not np.all(np.isfinite(baseline)) or not np.all(np.isfinite(branching)):
            raise ValueError("Hawkes parameters must be finite")
        if np.any(baseline < 0.0) or not np.any(baseline > 0.0):
            raise ValueError("baseline rates must be non-negative with positive total")
        if np.any(branching < 0.0):
            raise ValueError("branching coefficients must be non-negative")
        if not np.isfinite(self.decay) or self.decay <= 0.0:
            raise ValueError("decay must be finite and strictly positive")

        radius = float(np.max(np.abs(np.linalg.eigvals(branching))))
        if radius >= 1.0:
            raise ValueError(
                f"branching matrix must be subcritical; spectral radius is {radius:.6g}"
            )

        baseline.setflags(write=False)
        branching.setflags(write=False)
        object.__setattr__(self, "baseline", baseline)
        object.__setattr__(self, "branching", branching)
        object.__setattr__(self, "decay", float(self.decay))

    @property
    def n_types(self) -> int:
        return int(self.baseline.size)

    @property
    def spectral_radius(self) -> float:
        return float(np.max(np.abs(np.linalg.eigvals(self.branching))))


@dataclass(frozen=True)
class BookConfig:
    """Configuration for an aggregate price-level order book."""

    depth_levels: int = 8
    initial_level_volume: int = 50
    max_order_size: int = 5
    limit_offset_geometric_p: float = 0.65

    def __post_init__(self) -> None:
        if self.depth_levels < 1:
            raise ValueError("depth_levels must be at least one")
        if self.initial_level_volume < 1:
            raise ValueError("initial_level_volume must be positive")
        if self.max_order_size < 1:
            raise ValueError("max_order_size must be positive")
        if not 0.0 < self.limit_offset_geometric_p <= 1.0:
            raise ValueError("limit_offset_geometric_p must be in (0, 1]")


@dataclass(frozen=True)
class SimulationConfig:
    """Configuration for a synthetic book simulation."""

    horizon: float = 120.0
    seed: int = 7
    max_events: int = 100_000

    def __post_init__(self) -> None:
        if not np.isfinite(self.horizon) or self.horizon <= 0.0:
            raise ValueError("horizon must be finite and strictly positive")
        if self.max_events < 1:
            raise ValueError("max_events must be positive")
