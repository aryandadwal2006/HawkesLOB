"""Command-line interface for simulation and calibration."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from hawkeslob.calibration import fit_hawkes
from hawkeslob.config import HawkesParameters, SimulationConfig
from hawkeslob.diagnostics import exponential_ks_test, time_rescaled_intervals
from hawkeslob.events import EVENT_TYPE_TO_INDEX
from hawkeslob.simulator import default_hawkes_parameters, simulate


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _simulate_command(args: argparse.Namespace) -> int:
    parameters = default_hawkes_parameters()
    result = simulate(
        parameters=parameters,
        simulation_config=SimulationConfig(
            horizon=args.horizon,
            seed=args.seed,
            max_events=args.max_events,
        ),
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    event_path = output_dir / "events.csv"
    rows = [event.as_dict() for event in result.events]

    if rows:
        with event_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    else:
        event_path.write_text(
            "time,event_type,requested_quantity,quantity,price\n",
            encoding="utf-8",
        )

    summary = result.summary()
    _write_json(output_dir / "summary.json", summary)
    _write_json(
        output_dir / "parameters.json",
        {
            "baseline": parameters.baseline.tolist(),
            "branching": parameters.branching.tolist(),
            "decay": parameters.decay,
            "spectral_radius": parameters.spectral_radius,
        },
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _fit_command(args: argparse.Namespace) -> int:
    event_path = Path(args.events)
    times: list[float] = []
    marks: list[int] = []

    with event_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        if "time" not in fields or "event_type" not in fields:
            raise ValueError("CSV must contain time and event_type columns")
        for row in reader:
            times.append(float(row["time"]))
            marks.append(EVENT_TYPE_TO_INDEX[row["event_type"]])

    if not times:
        raise ValueError("event file contains no observations")

    event_times = np.asarray(times, dtype=float)
    event_marks = np.asarray(marks, dtype=np.int64)
    if args.horizon is not None:
        horizon = args.horizon
    else:
        summary_path = event_path.parent / "summary.json"
        if not summary_path.exists():
            raise ValueError(
                "provide --horizon, or place summary.json beside the event CSV"
            )
        horizon = float(json.loads(summary_path.read_text(encoding="utf-8"))["horizon"])

    if horizon < event_times[-1]:
        raise ValueError("horizon must not precede the final event")

    fit = fit_hawkes(
        event_times,
        event_marks,
        horizon,
        n_types=len(EVENT_TYPE_TO_INDEX),
        decay=args.decay,
        max_iterations=args.max_iterations,
    )
    fitted_parameters = HawkesParameters(fit.baseline, fit.branching, fit.decay)
    rescaled = time_rescaled_intervals(
        event_times, event_marks, fitted_parameters
    )
    payload = fit.as_dict()
    payload["time_rescaling"] = (
        exponential_ks_test(rescaled) if len(rescaled) >= 2 else None
    )
    payload["horizon"] = horizon
    payload["event_count"] = int(len(event_times))
    payload["model_warning"] = (
        "The simulated book disables infeasible event types. This fit applies "
        "the unconstrained Hawkes likelihood and is a diagnostic baseline, not "
        "a correctly specified likelihood for the state-dependent book process."
    )

    if args.output:
        _write_json(Path(args.output), payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if fit.success else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hawkeslob",
        description="Synthetic multivariate Hawkes limit-order-book simulator",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    simulation = subparsers.add_parser(
        "simulate", help="simulate a synthetic order book"
    )
    simulation.add_argument("--horizon", type=float, default=120.0)
    simulation.add_argument("--seed", type=int, default=7)
    simulation.add_argument("--max-events", type=int, default=100_000)
    simulation.add_argument("--output-dir", default="runs/example")
    simulation.set_defaults(handler=_simulate_command)

    calibration = subparsers.add_parser(
        "fit", help="fit a Hawkes model to event data"
    )
    calibration.add_argument(
        "events", help="CSV containing time and event_type columns"
    )
    calibration.add_argument("--decay", type=float, default=2.0)
    calibration.add_argument("--horizon", type=float, default=None)
    calibration.add_argument("--max-iterations", type=int, default=1_000)
    calibration.add_argument("--output", default=None)
    calibration.set_defaults(handler=_fit_command)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.handler(args))
