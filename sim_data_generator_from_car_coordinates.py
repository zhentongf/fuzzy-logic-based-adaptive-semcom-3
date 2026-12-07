"""Generate transmitter-to-receiver link conditions from SUMO positions."""

import argparse
import csv
import math
from pathlib import Path
import random


TRANSMITTER_IDS = tuple(f"f_{flow}.0" for flow in range(4))
RECEIVER_IDS = tuple(f"f_{flow}.{car}" for flow in range(4) for car in range(1, 15))
COLUMNS = ("time_s", "transmitter_id", "receiver_id", "snr_db", "distance_m", "bandwidth_bps")


def generate_conditions(input_csv: Path, output_csv: Path, seed: int = 2026) -> int:
    positions_by_second: dict[int, dict[str, tuple[float, float]]] = {}
    with input_csv.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"time_s", "vehicle_id", "x_m", "y_m"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing input columns: {', '.join(sorted(missing))}")
        for row in reader:
            x, y = row["x_m"].strip(), row["y_m"].strip()
            if x in {"", "-"} or y in {"", "-"}:
                continue
            position = (float(x), float(y))
            if all(map(math.isfinite, position)):
                positions = positions_by_second.setdefault(int(row["time_s"]), {})
                positions[row["vehicle_id"]] = position

    rng = random.Random(seed)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_csv.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(COLUMNS)
        for second, positions in sorted(positions_by_second.items()):
            for transmitter in TRANSMITTER_IDS:
                if transmitter not in positions:
                    continue
                for receiver in RECEIVER_IDS:
                    if receiver not in positions:
                        continue
                    distance = math.dist(positions[transmitter], positions[receiver])
                    if distance <= 400:
                        writer.writerow((second, transmitter, receiver,
                                         rng.uniform(0, 20), distance, rng.uniform(10, 1000)))
                        count += 1
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/sim_car_coordinates_from_sumo_baotou.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/sim_conditions_from_sumo.csv"))
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    count = generate_conditions(args.input, args.output, args.seed)
    print(f"Saved {count} conditions to {args.output}")
