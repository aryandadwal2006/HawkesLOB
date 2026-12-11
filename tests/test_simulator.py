from hawkeslob.config import SimulationConfig
from hawkeslob.simulator import simulate


def test_book_simulation_is_reproducible():
    config = SimulationConfig(horizon=60.0, seed=17, max_events=10_000)
    first = simulate(simulation_config=config)
    second = simulate(simulation_config=config)

    assert len(first.events) > 0
    assert len(first.events) == len(second.events)
    assert [event.as_dict() for event in first.events] == [
        event.as_dict() for event in second.events
    ]


def test_simulated_book_events_are_valid_and_ordered():
    result = simulate(
        simulation_config=SimulationConfig(horizon=80.0, seed=21)
    )
    times = [event.time for event in result.events]
    assert times == sorted(times)

    for event in result.events:
        if event.best_bid_after is not None and event.best_ask_after is not None:
            assert event.best_bid_after < event.best_ask_after
        if event.spread_after is not None:
            assert event.spread_after > 0
        assert event.quantity >= 1

    assert result.parameters.spectral_radius < 1.0
    assert result.summary()["event_count"] == len(result.events)
