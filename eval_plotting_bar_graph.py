"""Compare average adaptive-transmission metrics across channel-use settings."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


METRICS = {
    "cbr": "Mean Channel Bandwidth Ratio (CBR)",
    "mean_psnr_db": "Mean PSNR (dB)",
}


def plot_adaptive_means_bar_graph(config: dict) -> Path | None:
    """Save one bar per configured CSV for each adaptive-transmission metric."""
    plot_config = config["eval_plot"]
    csv_paths = plot_config.get("bar_results")
    if not plot_config.get("enabled", False) or not csv_paths:
        return None

    means = []
    for csv_path in csv_paths.values():
        results = pd.read_csv(csv_path, usecols=lambda c: (
            c in METRICS or c in {"transmission_mode", "bandwidth_utilization"}
        ))
        if "cbr" not in results:
            results.rename(columns={"bandwidth_utilization": "cbr"}, inplace=True)
        adaptive = results.loc[results["transmission_mode"].eq("adaptive"), list(METRICS)]
        if adaptive.empty:
            raise ValueError(f"No adaptive transmission rows in {csv_path}")
        averages = adaptive.mean()
        if averages.isna().any():
            missing = ", ".join(averages.index[averages.isna()])
            raise ValueError(f"No adaptive values for {missing} in {csv_path}")
        means.append(averages)

    output_dir = Path(plot_config.get("directory", "graphs"))
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    image_path = output_dir / f"adaptive_means_bar_graph_{timestamp}.png"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    try:
        for ax, (column, label) in zip(axes, METRICS.items()):
            bars = ax.bar(list(csv_paths), [average[column] for average in means])
            ax.bar_label(bars, fmt="%.3f", padding=3)
            ax.margins(y=0.15)
            ax.set_xlabel("Channel uses")
            ax.set_ylabel(label)
        fig.savefig(image_path, dpi=300)
    finally:
        plt.close(fig)
    print(f"Saved graph: {image_path}")
    return image_path
