"""Summarize MONKEY validation misses and false detections at score > 0.4.

Reproduce the official nearest-neighbor assignment before applying the score
threshold. Optionally render a contact sheet from a locally cached TIFF.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from evaluate_fasterrcnn_validation import SlideReader


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "fasterrcnn_validation"
CLASSES = {"lymphocytes": 0.004, "monocytes": 0.005, "inflammatory-cells": 0.005}
MM_PER_PIXEL = 0.24199951445730394 / 1000
THRESHOLD = 0.4


def load_points(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = json.loads(path.read_text(encoding="utf-8"))
    points = np.array([point["point"][:2] for point in data["points"]], dtype=float).reshape(-1, 2)
    scores = np.array([point.get("probability", 1.0) for point in data["points"]], dtype=float)
    return points, scores


def classify(gt: np.ndarray, pred: np.ndarray, scores: np.ndarray, radius: float) -> dict:
    """Use the same nearest-prediction-to-each-GT assignment as MONKEY."""
    pred_tree = cKDTree(pred)
    distances, indices = pred_tree.query(gt, distance_upper_bound=radius)
    matched = set()
    tp_gt = set()
    for gt_index, (distance, pred_index) in enumerate(zip(distances, indices)):
        if pred_index < len(pred) and distance <= radius and pred_index not in matched:
            matched.add(int(pred_index))
            if scores[pred_index] > THRESHOLD:
                tp_gt.add(gt_index)
    high_score = {index for index, score in enumerate(scores) if score > THRESHOLD}
    fp = sorted(high_score - matched)
    fn = sorted(set(range(len(gt))) - tp_gt)
    fp_distances = cKDTree(gt).query(pred[fp])[0] if fp else np.array([])
    fn_distances = cKDTree(pred[list(high_score)]).query(gt[fn])[0] if fn and high_score else np.array([])
    return {
        "gt": len(gt), "predictions_above_0_4": len(high_score),
        "tp": len(matched & high_score), "fp": len(fp), "fn": len(fn),
        "fp_within_radius_of_gt": int(np.count_nonzero(fp_distances <= radius)),
        "fn_within_radius_of_high_score_prediction": int(np.count_nonzero(fn_distances <= radius)),
        "fp_indices": fp, "fn_indices": fn,
    }


def render(case_id: str, name: str, gt: np.ndarray, pred: np.ndarray, scores: np.ndarray,
           errors: dict, radius: float, limit: int) -> Path:
    slide = ROOT / "data" / "validation" / case_id / "images" / f"{case_id}_PAS_CPG.tif"
    if not slide.is_file():
        raise FileNotFoundError(f"Download the original TIFF first: {slide}")
    size = 264
    panel = 300
    high_score = pred[scores > THRESHOLD]
    fn_distance = cKDTree(high_score).query(gt)[0]
    fp_distance = cKDTree(gt).query(pred)[0]
    fn_candidates = sorted(errors["fn_indices"],
                           key=lambda index: fn_distance[index], reverse=True)
    fp_candidates = sorted((index for index in errors["fp_indices"]
                            if fp_distance[index] > radius),
                           key=lambda index: scores[index], reverse=True)

    def spaced(indices: list[int], points: np.ndarray) -> list[int]:
        chosen = []
        for index in indices:
            if all(np.linalg.norm(points[index] - points[other]) > 0.05 for other in chosen):
                chosen.append(index)
            if len(chosen) == limit:
                break
        return chosen

    selected = [("FN", index, gt[index]) for index in spaced(fn_candidates, gt)]
    selected += [("FP", index, pred[index]) for index in spaced(fp_candidates, pred)]
    sheet = Image.new("RGB", (panel * limit, panel * 2), "white")
    reader = SlideReader(slide)
    try:
        for n, (kind, index, center) in enumerate(selected):
            cx, cy = center / MM_PER_PIXEL
            x = max(0, min(reader.width - size, round(cx - size / 2)))
            y = max(0, min(reader.height - size, round(cy - size / 2)))
            crop = reader.region(x, y, size)
            draw = ImageDraw.Draw(crop)
            for point in gt:
                px, py = point / MM_PER_PIXEL - np.array([x, y])
                if 0 <= px < size and 0 <= py < size:
                    draw.ellipse((px - 4, py - 4, px + 4, py + 4), outline="lime", width=2)
            for point, score in zip(pred, scores):
                if score <= THRESHOLD:
                    continue
                px, py = point / MM_PER_PIXEL - np.array([x, y])
                if 0 <= px < size and 0 <= py < size:
                    draw.line((px - 4, py, px + 4, py), fill="red", width=2)
                    draw.line((px, py - 4, px, py + 4), fill="red", width=2)
            col = n % limit
            row = n // limit
            sheet.paste(crop, (col * panel, row * panel + 24))
            label = f"{case_id} {kind} #{index}"
            if kind == "FP":
                label += f" score={scores[index]:.2f}"
            ImageDraw.Draw(sheet).text((col * panel + 4, row * panel + 4), label, fill="black")
    finally:
        reader.close()
    path = OUTPUT / f"error_examples_{case_id}_{name}.png"
    sheet.save(path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render-case", help="Render errors for this cached TIFF")
    parser.add_argument("--render-class", choices=CLASSES, default="inflammatory-cells")
    parser.add_argument("--examples", type=int, default=5)
    args = parser.parse_args()
    summary = json.loads((OUTPUT / "summary.json").read_text(encoding="utf-8"))
    if summary["status"] != "completed" or len(summary["cases"]) != 12:
        raise ValueError("Full validation must be completed first")
    results = {}
    for case_id in summary["cases"]:
        results[case_id] = {}
        class_points = {}
        class_errors = {}
        for name, radius in CLASSES.items():
            gt, _ = load_points(OUTPUT / "ground_truth" / f"{case_id}_{name}.json")
            pred, scores = load_points(OUTPUT / "input" / case_id / "output" / f"detected-{name}.json")
            errors = classify(gt, pred, scores, radius)
            class_points[name] = (gt, pred)
            class_errors[name] = errors
            results[case_id][name] = {key: value for key, value in errors.items()
                                      if not key.endswith("_indices")}
            if case_id == args.render_case and name == args.render_class:
                path = render(case_id, name, gt, pred, scores, errors, radius, args.examples)
                print(f"rendered={path}")
        for name, other in (("lymphocytes", "monocytes"), ("monocytes", "lymphocytes")):
            other_gt = class_points[other][0]
            fp_points = class_points[name][1][class_errors[name]["fp_indices"]]
            count = int(np.count_nonzero(cKDTree(other_gt).query(fp_points)[0] <= 0.005))
            results[case_id][name]["fp_within_5um_of_other_class_gt"] = count
    path = OUTPUT / "error_counts.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name in CLASSES:
        totals = {field: sum(results[case][name][field] for case in results)
                  for field in ("gt", "predictions_above_0_4", "tp", "fp", "fn",
                                "fp_within_radius_of_gt", "fn_within_radius_of_high_score_prediction")}
        if name != "inflammatory-cells":
            totals["fp_within_5um_of_other_class_gt"] = sum(
                results[case][name]["fp_within_5um_of_other_class_gt"] for case in results)
        print(name, totals)
    print(f"counts={path}")


if __name__ == "__main__":
    main()
