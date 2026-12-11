from pathlib import Path
import csv
import json

from hawkeslob.config import SimulationConfig
from hawkeslob.simulator import simulate


result = simulate(
    simulation_config=SimulationConfig(horizon=120.0, seed=7)
)

output = Path("runs/basic")
output.mkdir(parents=True, exist_ok=True)

rows = [event.as_dict() for event in result.events]
with (output / "events.csv").open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

(output / "summary.json").write_text(
    json.dumps(result.summary(), indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
print(json.dumps(result.summary(), indent=2, sort_keys=True))
