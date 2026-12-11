import numpy as np
import pytest

from hawkeslob.config import HawkesParameters
from hawkeslob.hawkes import ExponentialHawkesState, simulate_hawkes_events


def test_intensity_decays_exponentially():
    parameters = HawkesParameters(
        baseline=np.array([0.4, 0.2]),
        branching=np.array([[0.2, 0.1], [0.05, 0.15]]),
        decay=2.0,
    )
    state = ExponentialHawkesState(parameters)
    state.trigger(0)
    initial = state.intensity.copy()
    state.advance(0.5)
    expected = parameters.baseline + (initial - parameters.baseline) * np.exp(-1.0)
    np.testing.assert_allclose(state.intensity, expected)


def test_trigger_uses_target_by_source_convention():
    parameters = HawkesParameters(
        baseline=np.array([0.1, 0.1]),
        branching=np.array([[0.2, 0.0], [0.0, 0.3]]),
        decay=1.5,
    )
    state = ExponentialHawkesState(parameters)
    state.trigger(1)
    np.testing.assert_allclose(state.intensity, [0.1, 0.1 + 0.45])


def test_supercritical_branching_matrix_is_rejected():
    with pytest.raises(ValueError, match="subcritical"):
        HawkesParameters(
            baseline=np.array([1.0]),
            branching=np.array([[1.0]]),
            decay=1.0,
        )


def test_simulated_events_are_ordered_and_valid():
    parameters = HawkesParameters(
        baseline=np.array([0.8, 0.5]),
        branching=np.array([[0.2, 0.03], [0.02, 0.15]]),
        decay=1.4,
    )
    times, marks = simulate_hawkes_events(
        parameters, 100.0, np.random.default_rng(19)
    )
    assert len(times) > 50
    assert len(times) == len(marks)
    assert np.all(np.diff(times) >= 0.0)
    assert np.all((marks >= 0) & (marks < 2))
    assert np.all(times < 100.0)


def test_simulation_is_reproducible():
    parameters = HawkesParameters(
        baseline=np.array([0.8]),
        branching=np.array([[0.2]]),
        decay=1.0,
    )
    first = simulate_hawkes_events(parameters, 20.0, np.random.default_rng(4))
    second = simulate_hawkes_events(parameters, 20.0, np.random.default_rng(4))
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])
