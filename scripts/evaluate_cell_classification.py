"""Measure lymphocyte/monocyte labels among detected inflammatory cells.

Use the official MONKEY nearest-neighbor assignment for the combined class,
then inspect the predicted label of each matched detection above score 0.4.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "baseline": ROOT / "results" / "fasterrcnn_validation",
    "horizontal_flip": ROOT / "results" / "fasterrcnn_horizontal_flip_validation",
}
CLASSES = ("lymphocytes", "monocytes")
RADIUS_MM = 0.005
SCORE_THRESHOLD = 0.4


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def coordinates(data: dict) -> list[tuple[float, float]]:
    return [tuple(point["point"][:2]) for point in data["points"]]


def case_confusion(output: Path, case_id: str) -> dict:
    gt = {name: load_json(output / "ground_truth" / f"{case_id}_{name}.json")
          for name in (*CLASSES, "inflammatory-cells")}
    pred = {name: load_json(output / "input" / case_id / "output" / f"detected-{name}.json")
            for name in (*CLASSES, "inflammatory-cells")}
    labeled_gt = {point: name for name in CLASSES for point in coordinates(gt[name])}
    if len(labeled_gt) != sum(len(gt[name]["points"]) for name in CLASSES):
        raise ValueError(f"Ambiguous duplicated ground-truth coordinate: {case_id}")
    all_gt = coordinates(gt["inflammatory-cells"])
    if Counter(all_gt) != Counter(labeled_gt.keys()):
        raise ValueError(f"Combined ground truth differs from two classes: {case_id}")
    all_pred = pred["inflammatory-cells"]["points"]
    class_pred = pred["lymphocytes"]["points"] + pred["monocytes"]["points"]
    if [(point["point"][:2], point["probability"]) for point in all_pred] != [
        (point["point"][:2], point["probability"]) for point in class_pred
    ]:
        raise ValueError(f"Combined predictions differ from two classes: {case_id}")
    pred_labels = (["lymphocytes"] * len(pred["lymphocytes"]["points"])
                   + ["monocytes"] * len(pred["monocytes"]["points"]))
    pred_coords = np.asarray(coordinates(pred["inflammatory-cells"]), dtype=float)
    pred_scores = np.asarray([point["probability"] for point in all_pred], dtype=float)
    if not len(pred_coords):
        raise ValueError(f"No combined predictions for {case_id}")
    distances, indices = cKDTree(pred_coords).query(
        np.asarray(all_gt, dtype=float), distance_upper_bound=RADIUS_MM)
    matched_indices: set[int] = set()
    confusion = {actual: {predicted: 0 for predicted in CLASSES} for actual in CLASSES}
    missed = {name: 0 for name in CLASSES}
    for point, distance, index in zip(all_gt, distances, indices):
        actual = labeled_gt[point]
        if index < len(pred_coords) and distance <= RADIUS_MM and index not in matched_indices:
            matched_indices.add(int(index))
            if pred_scores[index] > SCORE_THRESHOLD:
                confusion[actual][pred_labels[index]] += 1
                continue
        missed[actual] += 1
    false_positives = {name: 0 for name in CLASSES}
    for index, (name, score) in enumerate(zip(pred_labels, pred_scores)):
        if score > SCORE_THRESHOLD and index not in matched_indices:
            false_positives[name] += 1
    return {"gt": {name: len(gt[name]["points"]) for name in CLASSES},
            "confusion": confusion, "missed": missed,
            "false_positives": false_positives}


def evaluate_run(output: Path) -> dict:
    summary = load_json(output / "summary.json")
    if summary["status"] != "completed" or len(summary["cases"]) != 12:
        raise ValueError(f"Full validation is required: {output}")
    cases = {case_id: case_confusion(output, case_id) for case_id in summary["cases"]}
    confusion = {actual: {predicted: sum(case["confusion"][actual][predicted]
                                         for case in cases.values())
                          for predicted in CLASSES} for actual in CLASSES}
    gt = {name: sum(case["gt"][name] for case in cases.values()) for name in CLASSES}
    missed = {name: sum(case["missed"][name] for case in cases.values()) for name in CLASSES}
    false_positives = {name: sum(case["false_positives"][name] for case in cases.values())
                       for name in CLASSES}
    matched = sum(sum(row.values()) for row in confusion.values())
    correct = sum(confusion[name][name] for name in CLASSES)
    if any(sum(confusion[name].values()) + missed[name] != gt[name] for name in CLASSES):
        raise ValueError("Class confusion does not account for all ground-truth points")
    combined = summary["metrics"]["inflammatory-cells"]
    fp = sum(false_positives.values())
    if (abs(matched / sum(gt.values()) - combined["recall_threshold=0_4"]) > 1e-12
            or abs(matched / (matched + fp) - combined["presicion_threshold=0_4"]) > 1e-12):
        raise ValueError("Conditional classification does not reproduce official detection metrics")
    return {"cases": summary["cases"], "checkpoint_sha256": summary["checkpoint_sha256"],
            "score_threshold": SCORE_THRESHOLD, "matching_radius_mm": RADIUS_MM,
            "ground_truth": gt, "confusion": confusion, "missed": missed,
            "false_positives": false_positives, "matched": matched, "correct": correct,
            "conditional_accuracy": correct / matched, "per_case": cases}


def main() -> None:
    results = {name: evaluate_run(output) for name, output in RUNS.items()}
    if results["baseline"]["cases"] != results["horizontal_flip"]["cases"]:
        raise ValueError("Runs must cover the same validation cases")
    path = ROOT / "results" / "classification_metrics.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, result in results.items():
        print(name, "confusion", result["confusion"], "missed", result["missed"],
              "false_positives", result["false_positives"],
              "matched", result["matched"], "conditional_accuracy", result["conditional_accuracy"])
    print(f"saved={path}")


if __name__ == "__main__":
    main()
