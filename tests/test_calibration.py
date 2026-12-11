import numpy as np

from hawkeslob.calibration import fit_hawkes, negative_log_likelihood
from hawkeslob.config import HawkesParameters
from hawkeslob.diagnostics import exponential_ks_test, time_rescaled_intervals
from hawkeslob.hawkes import simulate_hawkes_events


def test_likelihood_is_finite_for_valid_sequence():
    parameters = HawkesParameters(
        baseline=np.array([0.7]),
        branching=np.array([[0.2]]),
        decay=1.3,
    )
    times = np.array([0.2, 0.8, 1.1, 2.4, 3.0])
    marks = np.zeros(times.size, dtype=int)
    value = negative_log_likelihood(times, marks, 4.0, parameters)
    assert np.isfinite(value)


def test_fixed_decay_mle_recovers_univariate_parameters():
    true_parameters = HawkesParameters(
        baseline=np.array([0.8]),
        branching=np.array([[0.22]]),
        decay=1.5,
    )
    times, marks = simulate_hawkes_events(
        true_parameters, 2_000.0, np.random.default_rng(2026)
    )
    fit = fit_hawkes(
        times,
        marks,
        horizon=2_000.0,
        n_types=1,
        decay=1.5,
        max_iterations=500,
    )
    assert fit.success
    assert fit.spectral_radius < 1.0
    assert abs(fit.baseline[0] - true_parameters.baseline[0]) < 0.12
    assert abs(fit.branching[0, 0] - true_parameters.branching[0, 0]) < 0.08


def test_time_rescaling_is_positive_and_well_formed():
    parameters = HawkesParameters(
        baseline=np.array([0.8]),
        branching=np.array([[0.2]]),
        decay=1.5,
    )
    times, marks = simulate_hawkes_events(
        parameters, 400.0, np.random.default_rng(9)
    )
    intervals = time_rescaled_intervals(times, marks, parameters)
    assert len(intervals) == len(times)
    assert np.all(intervals >= 0.0)
    result = exponential_ks_test(intervals)
    assert result["sample_size"] == len(times)
    assert result["mean"] > 0.0
