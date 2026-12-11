import csv
import json

from hawkeslob.cli import main


def test_simulate_process_writes_calibration_dataset(tmp_path):
    result = main([
        "simulate-process",
        "--horizon", "80",
        "--seed", "13",
        "--output-dir", str(tmp_path),
    ])
    assert result == 0

    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["simulation_mode"] == "unconstrained_hawkes"
    assert summary["horizon"] == 80.0
    assert summary["event_count"] > 0

    with (tmp_path / "events.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == summary["event_count"]
    assert set(rows[0]) == {"time", "event_type"}
