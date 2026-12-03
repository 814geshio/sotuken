"""Save fatigue detection samples as a CSV file for later plotting."""

import csv
from datetime import datetime
from pathlib import Path
from typing import Iterable, Mapping


FIELDNAMES = (
    "elapsed_seconds",
    "recorded_at",
    "ear",
    "head_tilt",
    "touch_rate",
    "shoulder_tilt",
    "shoulder_y",
    "body_motion_std",
    "bpm",
    "posture_deviation",
    "posture_deviation_std",
    "perclos",
    "blink_rate_per_min",
    "fatigue_score",
)


def save_fatigue_history(history: Iterable[Mapping[str, object]]) -> str:
    """Write recorded detection samples to a timestamped CSV beside this file."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = Path(__file__).resolve().parent / f"fatigue_history_{timestamp}.csv"

    with output_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(history)

    return str(output_path)
