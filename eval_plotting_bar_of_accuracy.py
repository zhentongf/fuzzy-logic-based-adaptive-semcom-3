"""Plot strategy accuracy grouped by SNR, distance, and bandwidth."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


STRATEGIES = [
    ("all_semantic", "All semantic", "#d62728"),
    ("random_switching", "Random Switching", "#9467bd"),
    ("distance_based_probabilistic", "Distance-Based\nProbabilistic", "#ff7f0e"),
    ("adaptive", "Adaptive", "#1f77b4"),
    ("all_direct", "All direct", "#2ca02c"),
]

GROUPS = [
    ("snr_db", "SNR (dB)", [(0, 5), (5, 10), (10, 15), (15, 20)]),
    ("distance_m", "Distance (m)", [(0, 100), (100, 200), (200, 300), (300, 400)]),
    ("bandwidth_bps", "Bandwidth (bps)", [(10, 250), (250, 500), (500, 750), (750, 1000)]),
]


def _in_interval(values: pd.Series, low: float, high: float, final: bool) -> pd.Series:
    """Use left-inclusive/right-exclusive bins, including the last upper edge."""
    mask = values.ge(low) & values.lt(high)
    if final:
        mask |= values.eq(high)
    return mask


def _validate(frame: pd.DataFrame, csv_path: Path) -> None:
    required = {"snr_db", "distance_m", "bandwidth_bps", "transmission_mode", "classification_accuracy"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(
            f"{csv_path} is missing columns {sorted(missing)}. "
            "Regenerate evaluation results with classification_accuracy enabled."
        )


def _plot_file(csv_path: Path, output_dir: Path, timestamp: str) -> Path:
    frame = pd.read_csv(csv_path)
    _validate(frame, csv_path)
    # Rows are the three grouping dimensions; each row places its four bins side by side.
    fig, axes = plt.subplots(3, 4, figsize=(20, 13), sharey=True, constrained_layout=True)
    try:
        for row, (column, axis_label, intervals) in enumerate(GROUPS):
            for col, group_index in enumerate(range(4)):
                ax = axes[row, col]
                low, high = intervals[group_index]
                subset = frame.loc[_in_interval(frame[column], low, high, group_index == 3)]
                means = []
                colors = []
                labels = []
                for mode, label, color in STRATEGIES:
                    values = subset.loc[subset["transmission_mode"].eq(mode), "classification_accuracy"]
                    means.append(float(values.mean()) if not values.empty else np.nan)
                    labels.append(label)
                    colors.append(color)
                bars = ax.bar(np.arange(len(STRATEGIES)), means, color=colors, width=0.72)
                ax.bar_label(bars, labels=["" if np.isnan(v) else f"{v:.3f}" for v in means],
                             padding=2, fontsize=8, rotation=90)
                ax.set_xticks(np.arange(len(labels)), labels, rotation=22, ha="right", fontsize=8)
                ax.set_ylim(0.0, 1.08)
                ax.grid(axis="y", alpha=0.25)
                ax.set_axisbelow(True)
                ax.set_title(f"{axis_label}: {low:g}–{high:g}")
                if col == 0:
                    ax.set_ylabel(f"Group {group_index + 1}\nMean classification accuracy")
                if subset.empty:
                    ax.text(0.5, 0.5, "No data in interval", transform=ax.transAxes,
                            ha="center", va="center", color="dimgray")
        fig.suptitle(f"Classification Accuracy by Strategy — {csv_path.stem}", fontsize=15)
        output_path = output_dir / f"classification_accuracy_by_bins_{csv_path.stem}_{timestamp}.png"
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)
    print(f"Saved graph: {output_path}")
    return output_path


def plot_accuracy_bars(config: dict) -> list[Path]:
    """Save one 4x3 accuracy bar-chart figure for every configured bar_results CSV."""
    plot_config = config["eval_plot"]
    csv_paths = plot_config.get("bar_results", {})
    if not plot_config.get("enabled", False) or not csv_paths:
        return []
    output_dir = Path(plot_config.get("directory", "graphs"))
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return [_plot_file(Path(filename), output_dir, timestamp) for filename in csv_paths.values()]
