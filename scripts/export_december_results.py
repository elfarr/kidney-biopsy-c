"""Export the frozen December validation comparison as a CSV table and chart."""

from __future__ import annotations

import csv
from hashlib import sha256
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "baseline": ROOT / "results" / "fasterrcnn_validation",
    "horizontal_flip": ROOT / "results" / "fasterrcnn_horizontal_flip_validation",
}
CLASSES = ("inflammatory-cells", "lymphocytes", "monocytes")
FIELDS = (
    "froc_score",
    "presicion_threshold=0_4",
    "recall_threshold=0_4",
    "presicion_threshold=0_9",
    "recall_threshold=0_9",
)


def load_metrics(run_dir: Path) -> dict:
    path = run_dir / "official_output" / "metrics.json"
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    digest = sha256(path.read_bytes()).hexdigest()
    if summary["status"] != "completed" or len(summary["cases"]) != 12:
        raise ValueError(f"Incomplete validation run: {run_dir}")
    if digest != summary["metrics_sha256"]:
        raise ValueError(f"Official metrics checksum mismatch: {path}")
    metrics = json.loads(path.read_text(encoding="utf-8"))
    if summary["metrics"] != metrics:
        raise ValueError(f"Validation summary does not match official metrics: {run_dir}")
    return metrics


def main() -> None:
    metrics = {name: load_metrics(path) for name, path in RUNS.items()}
    table = ROOT / "docs" / "december_validation_metrics.csv"
    with table.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("variant", "class", *FIELDS))
        for name, values in metrics.items():
            for class_name in CLASSES:
                writer.writerow((name, class_name, *(values[class_name][field] for field in FIELDS)))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    colors = {"baseline": "#3565a4", "horizontal_flip": "#d4833d"}
    for index, (name, values) in enumerate(metrics.items()):
        offset = (index - 0.5) * 0.35
        axes[0].bar(
            [i + offset for i in range(len(CLASSES))],
            [values[class_name]["froc_score"] for class_name in CLASSES],
            width=0.35, label=name.replace("_", " "), color=colors[name],
        )
        combined = values["inflammatory-cells"]
        axes[1].bar(
            [i + offset for i in range(2)],
            [combined["presicion_threshold=0_4"], combined["recall_threshold=0_4"]],
            width=0.35, label=name.replace("_", " "), color=colors[name],
        )
    axes[0].set_xticks(range(len(CLASSES)), ["All cells", "Lymphocytes", "Monocytes"])
    axes[0].set_ylabel("FROC")
    axes[0].set_title("Official FROC on 12 validation cases")
    axes[1].set_xticks(range(2), ["Precision", "Recall"])
    axes[1].set_ylim(0, 0.45)
    axes[1].set_title("All cells at score > 0.4")
    for axis in axes:
        axis.legend(frameon=False)
        axis.spines[["top", "right"]].set_visible(False)
    figure = ROOT / "docs" / "figures" / "december_validation_comparison.png"
    fig.savefig(figure, dpi=160)
    plt.close(fig)
    print(f"wrote {table.relative_to(ROOT)} and {figure.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
