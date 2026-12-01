"""Run a simple nucleus detector on a small sample from the MONKEY tutorial loader."""

from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import logging
from pathlib import Path
import platform

import cv2
import numpy as np
from PIL import Image, ImageDraw
import yaml
from wholeslidedata.iterators import create_batch_iterator

from run_monkey_baseline import load_official_config, NOTEBOOK_SHA256, OFFICIAL_COMMIT


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "baseline_small.json"
OUTPUT_DIR = ROOT / "results" / "baseline_small"


def detect_centers(image: np.ndarray, settings: dict) -> np.ndarray:
    """Find small dark connected components in an RGB patch."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    mask = (gray < settings["gray_threshold"]).astype(np.uint8)
    count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = [i for i in range(1, count)
            if settings["min_component_area_px"] <= stats[i, cv2.CC_STAT_AREA]
            <= settings["max_component_area_px"]]
    return centroids[keep].astype(float).reshape(-1, 2)


def match_points(boxes: np.ndarray, predictions: np.ndarray, radius: float) -> tuple[int, int, int]:
    """Count unique patch-level matches; these are not official MONKEY metrics."""
    targets = (boxes[:, :2] + boxes[:, 2:4]) / 2
    used: set[int] = set()
    tp = 0
    for target in targets:
        if not len(predictions):
            break
        distances = np.linalg.norm(predictions - target, axis=1)
        nearest = int(np.argmin(distances))
        if distances[nearest] <= radius and nearest not in used:
            used.add(nearest)
            tp += 1
    return tp, len(predictions) - tp, len(targets) - tp


def save_overlay(image: np.ndarray, boxes: np.ndarray, predictions: np.ndarray, path: Path) -> None:
    overlay = Image.fromarray(image).copy()
    draw = ImageDraw.Draw(overlay)
    for x0, y0, x1, y1, *_ in boxes:
        draw.rectangle((float(x0), float(y0), float(x1), float(y1)), outline="#00ffff", width=2)
    for x, y in predictions:
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), outline="#ffcc00", width=1)
    overlay.save(path)


def run_case(item: dict, config: dict, logger: logging.Logger) -> dict:
    case_id = item["id"]
    yaml_path = ROOT / item["training_yaml"]
    pairs = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))["training"]
    if len(pairs) != 1 or any(not Path(file["path"]).is_file()
                                  for pair in pairs for file in pair.values()):
        raise ValueError(f"{case_id}: expected one existing image/annotation pair in {yaml_path}")
    if case_id not in Path(pairs[0]["wsi"]["path"]).name:
        raise ValueError(f"{case_id}: image path belongs to a different case")

    user_config = load_official_config()
    default = user_config["wholeslidedata"]["default"]
    default["yaml_source"] = str(yaml_path)
    default["image_backend"] = "tiffslide"
    default["batch_shape"]["batch_size"] = 1
    default["seed"] = config["seed"]

    total = {"patches": 0, "ground_truth_boxes": 0, "predictions": 0,
             "matched": 0, "unmatched_predictions": 0, "unmatched_boxes": 0}
    first_patch_hash = None
    with create_batch_iterator(user_config=user_config, mode="training", cpus=1,
                               number_of_batches=config["patches_per_case"]) as iterator:
        for index in range(config["patches_per_case"]):
            x_batch, y_batch, _ = next(iterator)
            image = x_batch[0].astype(np.uint8)
            boxes = y_batch[0][np.any(y_batch[0] != 0, axis=1)]
            predictions = detect_centers(image, config["detector"])
            tp, fp, fn = match_points(boxes, predictions, config["match_radius_px"])
            total["patches"] += 1
            total["ground_truth_boxes"] += len(boxes)
            total["predictions"] += len(predictions)
            total["matched"] += tp
            total["unmatched_predictions"] += fp
            total["unmatched_boxes"] += fn
            if index == 0:
                first_patch_hash = sha256(image.tobytes()).hexdigest()
                save_overlay(image, boxes, predictions, OUTPUT_DIR / f"{case_id}_first_patch.png")
    total["case_id"] = case_id
    total["first_patch_sha256"] = first_patch_hash
    logger.info("case=%s patches=%d boxes=%d predictions=%d matched=%d fp=%d fn=%d",
                case_id, total["patches"], total["ground_truth_boxes"],
                total["predictions"], total["matched"],
                total["unmatched_predictions"], total["unmatched_boxes"])
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes)
    case_ids = [item["id"] for item in config["cases"]]
    split = json.loads((ROOT / "configs" / "splits" / "monkey_public_v1.json").read_text(encoding="utf-8"))
    if (config["patches_per_case"] < 1 or len(case_ids) != len(set(case_ids))
            or not set(case_ids) <= set(split["train"])):
        raise ValueError("Configure at least one patch per distinct case, using train cases only")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("baseline_small")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%Y-%m-%dT%H:%M:%S")
    for handler in (logging.FileHandler(OUTPUT_DIR / "run.log", mode="w", encoding="utf-8"),
                    logging.StreamHandler()):
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    logger.info("config=%s sha256=%s", args.config, sha256(config_bytes).hexdigest())
    logger.info("cases=%s seed=%d patches_per_case=%d detector=%s match_radius_px=%s",
                [item["id"] for item in config["cases"]], config["seed"],
                config["patches_per_case"], config["detector"], config["match_radius_px"])
    try:
        results = [run_case(item, config, logger) for item in config["cases"]]
        summary = {
            "config": str(args.config),
            "config_sha256": sha256(config_bytes).hexdigest(),
            "official_commit": OFFICIAL_COMMIT,
            "official_training_notebook_sha256": NOTEBOOK_SHA256,
            "python": platform.python_version(),
            "versions": {name: version(name) for name in
                         ("wholeslidedata", "tiffslide", "opencv-python-headless", "numpy")},
            "evaluation": "exploratory patch-level center matching, not official challenge evaluation",
            "cases": results,
        }
        (OUTPUT_DIR / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        logger.info("completed cases=%d patches=%d boxes=%d predictions=%d matched=%d",
                    len(results), sum(item["patches"] for item in results),
                    sum(item["ground_truth_boxes"] for item in results),
                    sum(item["predictions"] for item in results),
                    sum(item["matched"] for item in results))
    except Exception:
        logger.exception("baseline run failed")
        raise


if __name__ == "__main__":
    main()
