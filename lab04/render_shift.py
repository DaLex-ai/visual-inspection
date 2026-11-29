"""Plot paired test-set false alarms and recall from the shift report."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render(report, destination):
    conditions = ("original", "dark_0_65", "blur_1_2pct")
    x = np.arange(len(conditions))
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    metrics = (
        ("false_alarms", "normal_count", "Ложные тревоги"),
        ("detected", "anomaly_count", "Найденные аномалии"),
    )
    for axis, (numerator, denominator, title) in zip(axes, metrics):
        for recipe, offset, name, color in (
            ("bottle", -0.18, "Бутылки", "#176d9c"),
            ("screw_bag", 0.18, "Комплекты", "#ba502d"),
        ):
            rows = report["results"][recipe]
            rates = [100 * rows[c][numerator] / rows[c][denominator] for c in conditions]
            bars = axis.bar(x + offset, rates, width=0.34, label=name, color=color)
            axis.bar_label(bars, fmt="%.0f%%", padding=3, fontsize=9)
        axis.set_title(title)
        axis.set_xticks(x, ["Исходные", "Темнее", "Размытые"])
        axis.set_ylim(0, 112)
        axis.grid(axis="y", alpha=0.19)
        axis.set_axisbelow(True)
    axes[0].set_ylabel("Доля, %")
    handles, labels = axes[1].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    figure.suptitle("Изменение условий съёмки при фиксированных порогах")
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(json.loads(args.report.read_text(encoding="utf-8")), args.output)


if __name__ == "__main__":
    main()
