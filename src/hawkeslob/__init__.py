"""Synthetic limit-order-book research using multivariate Hawkes processes."""

from hawkeslob.config import BookConfig, HawkesParameters, SimulationConfig
from hawkeslob.events import BookEvent, EventType
from hawkeslob.simulator import SimulationResult, default_hawkes_parameters, simulate

__all__ = [
    "BookConfig",
    "BookEvent",
    "EventType",
    "HawkesParameters",
    "SimulationConfig",
    "SimulationResult",
    "default_hawkes_parameters",
    "simulate",
]

__version__ = "0.1.0"
