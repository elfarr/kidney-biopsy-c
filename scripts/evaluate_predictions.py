"""Draft MONKEY point matching for one case and one cell class (no FROC)."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from math import floor, isfinite
from pathlib import Path
import re


RADII_MM = {"lymphocytes": 0.004, "monocytes": 0.005, "inflammatory-cells": 0.005}
THRESHOLDS = (0.4, 0.9)


def load_points(path: Path, cell_type: str, *, predictions: bool) -> list[tuple[float, float, float | None]]:
    """Read Grand Challenge Multiple points JSON; ignore optional third coordinate."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("type") != "Multiple points" or data.get("name") != cell_type:
        raise ValueError(f"{path}: expected 'Multiple points' for {cell_type}")
    if not isinstance(data.get("points"), list):
        raise ValueError(f"{path}: missing points list")
    result = []
    for index, item in enumerate(data["points"]):
        point = item.get("point") if isinstance(item, dict) else None
        if not isinstance(point, list) or len(point) < 2:
            raise ValueError(f"{path}: point {index} needs x and y")
        x, y = point[:2]
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not isfinite(value) for value in (x, y)):
            raise ValueError(f"{path}: point {index} has invalid coordinates")
        probability = item.get("probability") if predictions else None
        if predictions and (isinstance(probability, bool)
                            or not isinstance(probability, (int, float))
                            or not isfinite(probability) or not 0 <= probability <= 1):
            raise ValueError(f"{path}: point {index} needs probability in [0, 1]")
        result.append((float(x), float(y), float(probability) if predictions else None))
    return result


def to_mm(points: list[tuple[float, float, float | None]], unit: str,
          spacing_um: float | None) -> list[tuple[float, float, float | None]]:
    factor = spacing_um / 1000 if unit == "pixel" else 1.0
    return [(x * factor, y * factor, probability) for x, y, probability in points]


def match_coordinates(ground_truth: list[tuple[float, float, float | None]],
                      predictions: list[tuple[float, float, float | None]],
                      radius_mm: float) -> tuple[list[dict], list[int], list[int]]:
    """Follow the official GT-to-nearest-prediction rule, with one use per prediction."""
    grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, (x, y, _) in enumerate(predictions):
        grid[(floor(x / radius_mm), floor(y / radius_mm))].append(index)

    matches: list[dict] = []
    used: set[int] = set()
    unmatched_gt: list[int] = []
    for gt_index, (gx, gy, _) in enumerate(ground_truth):
        cell_x, cell_y = floor(gx / radius_mm), floor(gy / radius_mm)
        nearest: tuple[float, int] | None = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for pred_index in grid.get((cell_x + dx, cell_y + dy), []):
                    px, py, _ = predictions[pred_index]
                    distance_sq = (gx - px) ** 2 + (gy - py) ** 2
                    if distance_sq <= radius_mm ** 2:
                        candidate = (distance_sq, pred_index)
                        if nearest is None or candidate < nearest:
                            nearest = candidate
        # The official evaluator does not try the second-nearest point if this one is used.
        if nearest is None or nearest[1] in used:
            unmatched_gt.append(gt_index)
            continue
        distance_sq, pred_index = nearest
        used.add(pred_index)
        matches.append({"ground_truth_index": gt_index, "prediction_index": pred_index,
                        "distance_mm": distance_sq ** 0.5,
                        "probability": predictions[pred_index][2]})
    unmatched_predictions = [i for i in range(len(predictions)) if i not in used]
    return matches, unmatched_gt, unmatched_predictions


def precision_recall(matches: list[dict], unmatched_predictions: list[int],
                     predictions: list[tuple[float, float, float | None]],
                     total_gt: int, threshold: float) -> dict:
    matched = {item["prediction_index"] for item in matches}
    tp = sum(predictions[i][2] > threshold for i in matched)
    fp = sum(predictions[i][2] > threshold for i in unmatched_predictions)
    return {"threshold_strictly_greater_than": threshold, "tp": tp, "fp": fp,
            "fn": total_gt - tp, "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / total_gt if total_gt else 0.0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--case-id", required=True, help="MONKEY case ID, for example D_P000019")
    parser.add_argument("--class", dest="cell_type", choices=RADII_MM, required=True)
    parser.add_argument("--gt-unit", choices=("pixel", "mm"), required=True)
    parser.add_argument("--pred-unit", choices=("pixel", "mm"), required=True)
    parser.add_argument("--spacing-um", type=float,
                        help="Level-0 micrometres per pixel; required when either file uses pixels")
    parser.add_argument("--output", type=Path, help="Write detailed matching to this JSON file")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-D]_P\d{6}", args.case_id):
        parser.error("--case-id must be a full MONKEY case ID")
    if args.ground_truth.name != f"{args.case_id}_{args.cell_type}.json":
        parser.error("ground-truth filename must match --case-id and --class")
    if (args.gt_unit == "pixel" or args.pred_unit == "pixel") and args.spacing_um is None:
        parser.error("--spacing-um is required to convert pixel coordinates")
    if args.spacing_um is not None and (not isfinite(args.spacing_um) or args.spacing_um <= 0):
        parser.error("--spacing-um must be finite and positive")

    gt = to_mm(load_points(args.ground_truth, args.cell_type, predictions=False),
               args.gt_unit, args.spacing_um)
    pred = to_mm(load_points(args.predictions, args.cell_type, predictions=True),
                 args.pred_unit, args.spacing_um)
    radius = RADII_MM[args.cell_type]
    matches, missed_gt, extra_pred = match_coordinates(gt, pred, radius)
    result = {
        "case_id": args.case_id,
        "class": args.cell_type,
        "ground_truth": str(args.ground_truth),
        "predictions": str(args.predictions),
        "gt_unit": args.gt_unit,
        "pred_unit": args.pred_unit,
        "spacing_um_per_pixel": args.spacing_um,
        "radius_mm": radius,
        "counts": {"gt": len(gt), "predictions": len(pred), "tp": len(matches),
                   "fp": len(extra_pred), "fn": len(missed_gt)},
        "thresholds": [precision_recall(matches, extra_pred, pred, len(gt), value)
                       for value in THRESHOLDS],
        "matches": matches,
        "unmatched_ground_truth_indices": missed_gt,
        "unmatched_prediction_indices": extra_pred,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("case_id", "class", "radius_mm", "counts", "thresholds")},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
