"""Run the frozen Faster R-CNN on all validation ROIs and the official MONKEY evaluator.

Each WSI is downloaded, evaluated and removed before the next one so that the
12 validation cases fit on a small disk. Predictions and ground truth persist.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import ceil, floor, isfinite
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union
import tifffile
import torch

from prepare_monkey_sample import download_slide, download_small, head
from run_official_eval_examples import EVALUATOR_SHA256_LF, SequentialPool
from train_fasterrcnn_baseline import build_model, load_run_config


ROOT = Path(__file__).resolve().parents[1]
REPRODUCTIONS = ROOT / "results" / "reproductions"
CONFIG_PATH = ROOT / "configs" / "fasterrcnn_validation.json"
IMPROVED_CONFIG_PATH = ROOT / "configs" / "fasterrcnn_horizontal_flip_validation.json"
TRAIN_SUMMARY_PATH = ROOT / "results" / "fasterrcnn_baseline" / "summary.json"
OFFICIAL = ROOT / "results" / "official-git" / "evaluation"
OUTPUT = ROOT / "results" / "fasterrcnn_validation"
LOG = ROOT / "docs" / "fasterrcnn_validation.log"
CLASSES = ("lymphocytes", "monocytes", "inflammatory-cells")
CLASS_IDS = {1: "lymphocytes", 2: "monocytes"}


def sha(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")


def validate_inputs(config: dict) -> tuple[list[str], str, str]:
    split_path = ROOT / config["split"]
    split_bytes = split_path.read_bytes()
    split_hash = sha256(split_bytes).hexdigest()
    if split_hash != config["split_sha256"]:
        raise ValueError("Locked case split checksum mismatch")
    split = json.loads(split_bytes)
    ids = split["validation"]
    if len(ids) != 12 or len(set(ids)) != 12:
        raise ValueError("Expected 12 unique validation cases")
    if set(ids) & (set(split["train"]) | set(split["test"])):
        raise ValueError("Validation overlaps train or test")
    train_summary = json.loads(TRAIN_SUMMARY_PATH.read_text(encoding="utf-8"))
    training_config_path = ROOT / config.get("training_config", "configs/fasterrcnn_baseline.json")
    if train_summary["provenance"]["config_sha256"] != sha(training_config_path):
        raise ValueError("Training run used a different configuration")
    if ("training_config_sha256" in config
            and sha(training_config_path) != config["training_config_sha256"]):
        raise ValueError("Training configuration checksum mismatch")
    checkpoint = ROOT / config["checkpoint"]
    checkpoint_hash = sha(checkpoint)
    if (train_summary["status"] != "completed" or train_summary["train_cases"] != 57
            or checkpoint_hash != train_summary["checkpoint_sha256"]
            or train_summary["checkpoint"].replace("\\", "/") != config["checkpoint"]
            or checkpoint_hash != config["checkpoint_sha256"]):
        raise ValueError("Training checkpoint provenance mismatch")
    if config["official_commit"] != "39ac881a2877e5f3ecab99b1ae6993bbe38f837b":
        raise ValueError("Unexpected official evaluator commit")
    commit = subprocess.run(["git", "-c", f"safe.directory={OFFICIAL.parent}",
                             "-C", str(OFFICIAL.parent), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    source_hash = sha256((OFFICIAL / "evaluate.py").read_text(encoding="utf-8")
                         .replace("\r\n", "\n").encode("utf-8")).hexdigest()
    if commit != config["official_commit"] or source_hash != EVALUATOR_SHA256_LF:
        raise ValueError("Pinned official evaluator is missing or changed")
    if (config["model_patch_size_px"] != 128 or config["model_spacing_um_per_px"] != 0.5
            or config["level0_spacing_um_per_px"] != 0.24199951445730394
            or config["tile_stride_fraction"] != 0.75 or config["minimum_model_score"] != 0.01):
        raise ValueError("Unexpected inference geometry or score settings")
    return ids, split_hash, checkpoint_hash


def load_model(config: dict) -> torch.nn.Module:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable")
    training_config_path = ROOT / config.get("training_config", "configs/fasterrcnn_baseline.json")
    train_config, _, _ = load_run_config(training_config_path)
    model = build_model(train_config)
    checkpoint = torch.load(ROOT / config["checkpoint"], map_location="cpu", weights_only=True)
    if checkpoint["config"] != train_config:
        raise ValueError("Checkpoint training configuration mismatch")
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval().to("cuda")
    return model


class SlideReader:
    """Keep a TIFF open and cache decoded level-0 tiles across overlapping patches."""

    def __init__(self, path: Path, cache_tiles: int = 64):
        self.tiff = tifffile.TiffFile(path)
        self.page = self.tiff.pages[0]
        if not self.page.is_tiled:
            raise ValueError(f"Expected a tiled TIFF: {path}")
        self.source = path.open("rb")
        self.width = int(self.page.imagewidth)
        self.height = int(self.page.imagelength)
        self.tiles_per_row = ceil(self.width / self.page.tilewidth)
        self.cache: OrderedDict[int, Image.Image] = OrderedDict()
        self.cache_tiles = cache_tiles

    def close(self) -> None:
        self.source.close()
        self.tiff.close()

    def _tile(self, index: int) -> Image.Image:
        if index in self.cache:
            image = self.cache.pop(index)
            self.cache[index] = image
            return image
        self.source.seek(self.page.dataoffsets[index])
        encoded = self.source.read(self.page.databytecounts[index])
        if len(encoded) != self.page.databytecounts[index]:
            raise ValueError(f"Incomplete TIFF tile {index}")
        decoded, _, _ = self.page.decode(encoded, index, jpegtables=self.page.jpegtables)
        if decoded is None:
            raise ValueError(f"Cannot decode TIFF tile {index}")
        image = Image.fromarray(decoded[0]).convert("RGB")
        self.cache[index] = image
        if len(self.cache) > self.cache_tiles:
            self.cache.popitem(last=False)
        return image

    def region(self, x: int, y: int, size: int) -> Image.Image:
        if x < 0 or y < 0 or x + size > self.width or y + size > self.height:
            raise ValueError("Patch exceeds level-0 TIFF")
        region = Image.new("RGB", (size, size), (255, 255, 255))
        for ty in range(y // self.page.tilelength, ceil((y + size) / self.page.tilelength)):
            for tx in range(x // self.page.tilewidth, ceil((x + size) / self.page.tilewidth)):
                index = ty * self.tiles_per_row + tx
                region.paste(self._tile(index),
                             (tx * self.page.tilewidth - x, ty * self.page.tilelength - y))
        return region


def axis_origins(polygons: list[Polygon], axis: int, extent: int,
                 tile_size: int, stride: int) -> list[int]:
    max_origin = extent - tile_size
    if max_origin < 0:
        raise ValueError("Slide smaller than one model patch")
    values = set()
    for polygon in polygons:
        low, high = (polygon.bounds[0], polygon.bounds[2]) if axis == 0 else (polygon.bounds[1], polygon.bounds[3])
        first = max(0, floor((low - tile_size) / stride))
        last = max(0, ceil(high / stride))
        for i in range(first, last + 1):
            values.add(min(i * stride, max_origin))
    return sorted(values)


def ownership(origins: list[int], tile_size: int) -> dict[int, tuple[float, float]]:
    result = {}
    for index, origin in enumerate(origins):
        previous = origins[index - 1] if index else None
        following = origins[index + 1] if index + 1 < len(origins) else None
        left = ((previous + tile_size + origin) / 2
                if previous is not None and previous + tile_size > origin else origin)
        right = ((origin + tile_size + following) / 2
                 if following is not None and origin + tile_size > following else origin + tile_size)
        result[origin] = (left, right)
    return result


def plan_tiles(annotation: dict, width: int, height: int,
               config: dict) -> tuple[list[tuple[int, int, float, float, float, float]], object, int]:
    polygons = [Polygon(roi["polygon"]) for roi in annotation["rois"]]
    if not polygons or any(not p.is_valid or p.area <= 0 for p in polygons):
        raise ValueError("Invalid validation ROI polygon")
    area = sum(p.area for p in polygons)
    if abs(area - annotation["area_rois"]) > max(1.0, area * 1e-5):
        raise ValueError("ROI area does not match annotation metadata")
    union = unary_union(polygons)
    size = round(config["model_patch_size_px"] * config["model_spacing_um_per_px"]
                 / config["level0_spacing_um_per_px"])
    stride = round(size * config["tile_stride_fraction"])
    xs = axis_origins(polygons, 0, width, size, stride)
    ys = axis_origins(polygons, 1, height, size, stride)
    xowners = ownership(xs, size)
    yowners = ownership(ys, size)
    planned = []
    owners = []
    for y in ys:
        for x in xs:
            left, right = xowners[x]
            top, bottom = yowners[y]
            rectangle = box(left, top, right, bottom)
            if union.intersects(rectangle):
                planned.append((x, y, left, top, right, bottom))
                owners.append(rectangle)
    uncovered = union.difference(unary_union(owners)).area
    if uncovered > max(1.0, union.area * 1e-6):
        raise ValueError(f"ROI tiling leaves {uncovered:.1f} level-0 pixels uncovered")
    return planned, union, size


def annotation_paths(case_id: str) -> tuple[Path, dict[str, Path]]:
    base = ROOT / "data" / "validation" / case_id / "annotations"
    pixel = base / "json_pixel" / f"{case_id}_inflammatory-cells.json"
    download_small(f"annotations/json_pixel/{pixel.name}", pixel)
    gt = {}
    for name in CLASSES:
        path = base / "json_mm" / f"{case_id}_{name}.json"
        download_small(f"annotations/json_mm/{path.name}", path)
        gt[name] = path
    pixel_data = json.loads(pixel.read_text(encoding="utf-8"))
    if pixel_data["name"] != "inflammatory-cells" or not pixel_data.get("rois"):
        raise ValueError(f"Invalid pixel ROI annotation for {case_id}")
    mm_data = json.loads(gt["inflammatory-cells"].read_text(encoding="utf-8"))
    if len(mm_data["points"]) != len(pixel_data["points"]):
        raise ValueError(f"Pixel/mm annotation count mismatch for {case_id}")
    for pixel_point, mm_point in zip(pixel_data["points"][:10], mm_data["points"][:10]):
        expected = [value * 0.24199951445730394 / 1000 for value in pixel_point["point"][:2]]
        if any(abs(a - b) > 1e-7 for a, b in zip(expected, mm_point["point"][:2])):
            raise ValueError(f"Pixel/mm coordinate mismatch for {case_id}")
    return pixel, gt


def prediction_json(name: str, points: list[tuple[float, float, float]], spacing: float) -> dict:
    return {"name": name, "type": "Multiple points", "version": {"major": 1, "minor": 0},
            "points": [{"name": f"Point {i}", "point": [x, y, spacing], "probability": score}
                       for i, (x, y, score) in enumerate(points)]}


def case_is_cached(case_id: str, config_hash: str, checkpoint_hash: str) -> bool:
    summary_path = OUTPUT / "cases" / f"{case_id}.json"
    if not summary_path.is_file():
        return False
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if (summary.get("status") != "completed" or summary.get("config_sha256") != config_hash
            or summary.get("checkpoint_sha256") != checkpoint_hash):
        return False
    return all((OUTPUT / item["path"]).is_file()
               and sha(OUTPUT / item["path"]) == item["sha256"]
               for item in summary["outputs"].values())


def process_case(case_id: str, model: torch.nn.Module, config: dict,
                 config_hash: str, checkpoint_hash: str, log) -> None:
    if case_is_cached(case_id, config_hash, checkpoint_hash):
        log(f"case={case_id} cached=true")
        return
    pixel_path, gt_paths = annotation_paths(case_id)
    pixel_annotation = json.loads(pixel_path.read_text(encoding="utf-8"))
    for name, path in gt_paths.items():
        destination = OUTPUT / "ground_truth" / path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["name"] != name or not data.get("rois") or data["area_rois"] <= 0:
            raise ValueError(f"Invalid mm ground truth: {path}")
    slide = ROOT / "data" / "validation" / case_id / "images" / f"{case_id}_PAS_CPG.tif"
    expected = int(head(
        f"https://monkey-training.s3.amazonaws.com/images/pas-cpg/{slide.name}"
    ).headers["Content-Length"])
    if not slide.exists() and shutil.disk_usage(ROOT).free < expected + 256 * 1024 * 1024:
        raise RuntimeError(f"Insufficient disk space for {slide.name}")
    download_slide(f"images/pas-cpg/{slide.name}", slide, workers=8)
    started = time.monotonic()
    detections = {name: [] for name in CLASS_IDS.values()}
    with torch.inference_mode():
        reader = SlideReader(slide)
        try:
            planned, roi, tile_size = plan_tiles(pixel_annotation, reader.width, reader.height, config)
            log(f"case={case_id} tiles={len(planned)} roi_area_px2={pixel_annotation['area_rois']:.1f}")
            scale = tile_size / config["model_patch_size_px"]
            mm_per_pixel = config["level0_spacing_um_per_px"] / 1000
            for index, (x, y, left, top, right, bottom) in enumerate(planned, 1):
                image = reader.region(x, y, tile_size).resize(
                    (config["model_patch_size_px"], config["model_patch_size_px"]),
                    Image.Resampling.BILINEAR)
                array = np.asarray(image, dtype=np.uint8)
                tensor = torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1))).float().div_(255).to("cuda")
                output = model([tensor])[0]
                boxes = output["boxes"].cpu().numpy()
                labels = output["labels"].cpu().numpy()
                scores = output["scores"].cpu().numpy()
                for bounds, label, score in zip(boxes, labels, scores):
                    if score < config["minimum_model_score"]:
                        continue
                    cx = x + float((bounds[0] + bounds[2]) / 2) * scale
                    cy = y + float((bounds[1] + bounds[3]) / 2) * scale
                    if not (left <= cx < right and top <= cy < bottom):
                        continue
                    if not roi.covers(Point(cx, cy)):
                        continue
                    name = CLASS_IDS.get(int(label))
                    if name is None:
                        raise ValueError(f"Unexpected predicted class {label}")
                    detections[name].append((cx * mm_per_pixel, cy * mm_per_pixel, float(score)))
                if index % 100 == 0 or index == len(planned):
                    log(f"case={case_id} tile={index}/{len(planned)} elapsed_s={time.monotonic()-started:.1f}")
        finally:
            reader.close()
    detections["inflammatory-cells"] = detections["lymphocytes"] + detections["monocytes"]
    outputs = {}
    for name in CLASSES:
        path = OUTPUT / "input" / case_id / "output" / f"detected-{name}.json"
        write_json(path, prediction_json(name, detections[name], config["level0_spacing_um_per_px"]))
        outputs[name] = {"path": str(path.relative_to(OUTPUT)), "sha256": sha(path),
                         "predictions": len(detections[name])}
    summary = {"status": "completed", "case_id": case_id,
               "config_sha256": config_hash, "checkpoint_sha256": checkpoint_hash,
               "slide_size": slide.stat().st_size, "slide_dimensions": [reader.width, reader.height],
               "roi_area_px2": pixel_annotation["area_rois"], "tiles": len(planned),
               "seconds": time.monotonic() - started, "outputs": outputs,
               "ground_truth_sha256": {name: sha(path) for name, path in gt_paths.items()}}
    write_json(OUTPUT / "cases" / f"{case_id}.json", summary)
    log(f"case={case_id} predictions={ {name: outputs[name]['predictions'] for name in CLASSES} } seconds={summary['seconds']:.1f}")
    if config["remove_downloaded_slide_after_prediction"]:
        slide.unlink()
        log(f"case={case_id} slide_cache_removed=true")


def evaluate_official(case_ids: list[str], config: dict, log) -> dict:
    template = json.loads((OFFICIAL / "test" / "predictions.json").read_text(encoding="utf-8"))[0]
    jobs = []
    for case_id in case_ids:
        job = deepcopy(template)
        job["pk"] = case_id
        job["inputs"][0]["image"]["name"] = f"{case_id}_PAS_CPG.tif"
        jobs.append(job)
    write_json(OUTPUT / "input" / "predictions.json", jobs)
    official_output = OUTPUT / "official_output"
    official_output.mkdir(parents=True, exist_ok=True)
    cache = OUTPUT / "matplotlib_cache"
    cache.mkdir(exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(cache)
    sys.path.insert(0, str(OFFICIAL))
    spec = spec_from_file_location("official_monkey_validation_evaluator", OFFICIAL / "evaluate.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load official MONKEY evaluator")
    evaluator = module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    evaluator.INPUT_DIRECTORY = OUTPUT / "input"
    evaluator.OUTPUT_DIRECTORY = official_output
    evaluator.GROUND_TRUTH_DIRECTORY = OUTPUT / "ground_truth"
    evaluator.Pool = SequentialPool
    with (OUTPUT / "official_run.log").open("w", encoding="utf-8") as report, redirect_stdout(report), redirect_stderr(report):
        evaluator.main()
    metrics_path = official_output / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    details = json.loads((official_output / "monkey-evaluation-details.json").read_text(encoding="utf-8"))
    if set(details["per_slide"]) != set(case_ids) or set(metrics) != set(CLASSES):
        raise ValueError("Official evaluator did not cover all validation cases and classes")
    for name in CLASSES:
        for field in ("froc_score", "presicion_threshold=0_4", "recall_threshold=0_4",
                      "presicion_threshold=0_9", "recall_threshold=0_9"):
            if not isfinite(metrics[name][field]):
                raise ValueError(f"Nonfinite {field} for {name}")
    log(f"official_evaluator_completed=true metrics_sha256={sha(metrics_path)}")
    return metrics


def main() -> None:
    global OUTPUT, LOG, TRAIN_SUMMARY_PATH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--case-id", help="Process one validation case, then stop")
    parser.add_argument("--training-run-dir", type=Path,
                        help="Fresh training run under results/reproductions/")
    parser.add_argument("--output-dir", type=Path,
                        help="Separate resumable validation output under results/reproductions/")
    args = parser.parse_args()
    if (args.training_run_dir is None) != (args.output_dir is None):
        raise ValueError("Provide --training-run-dir and --output-dir together")
    if args.config.resolve() == IMPROVED_CONFIG_PATH.resolve():
        OUTPUT = ROOT / "results" / "fasterrcnn_horizontal_flip_validation"
        LOG = ROOT / "docs" / "fasterrcnn_horizontal_flip_validation.log"
        TRAIN_SUMMARY_PATH = ROOT / "results" / "fasterrcnn_horizontal_flip" / "summary.json"
    elif args.config.resolve() != CONFIG_PATH.resolve():
        raise ValueError("Use a pinned validation config")
    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes)
    if args.config.resolve() == IMPROVED_CONFIG_PATH.resolve():
        baseline = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        comparable = ("split", "split_sha256", "official_commit", "level0_spacing_um_per_px",
                      "model_patch_size_px", "model_spacing_um_per_px",
                      "tile_stride_fraction", "minimum_model_score",
                      "remove_downloaded_slide_after_prediction")
        if any(config[key] != baseline[key] for key in comparable):
            raise ValueError("Improved validation must use the baseline evaluation protocol")
        if config.get("training_config") != "configs/fasterrcnn_horizontal_flip.json":
            raise ValueError("Unexpected improved training configuration")
    if args.training_run_dir is not None:
        training_dir = args.training_run_dir.resolve()
        output_dir = args.output_dir.resolve()
        for path in (training_dir, output_dir):
            if not path.is_relative_to(REPRODUCTIONS.resolve()) or path == REPRODUCTIONS.resolve():
                raise ValueError("Reproduction directories must be under results/reproductions/")
        if training_dir == output_dir:
            raise ValueError("Training and validation directories must differ")
        TRAIN_SUMMARY_PATH = training_dir / "summary.json"
        checkpoint = training_dir / "model.pt"
        config["checkpoint"] = str(checkpoint.relative_to(ROOT)).replace("\\", "/")
        config["checkpoint_sha256"] = sha(checkpoint)
        OUTPUT = output_dir
        LOG = output_dir / "validation.log"
        config_bytes = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    config_hash = sha256(config_bytes).hexdigest()
    case_ids, split_hash, checkpoint_hash = validate_inputs(config)
    if args.case_id and args.case_id not in case_ids:
        raise ValueError("Only a locked validation case may be selected")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as log_file:
        def log(message: str) -> None:
            print(message, flush=True)
            log_file.write(message + "\n")
            log_file.flush()

        log(f"started_utc={datetime.now(timezone.utc).isoformat()} config_sha256={config_hash}")
        log(f"validation_cases={case_ids} split_sha256={split_hash} checkpoint_sha256={checkpoint_hash}")
        log(f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'} torch={torch.__version__}")
        model = load_model(config)
        selected = [args.case_id] if args.case_id else case_ids
        for case_id in selected:
            process_case(case_id, model, config, config_hash, checkpoint_hash, log)
        complete = sum(case_is_cached(case_id, config_hash, checkpoint_hash) for case_id in case_ids)
        log(f"complete_cases={complete}/12")
        if complete == 12:
            metrics = evaluate_official(case_ids, config, log)
            summary = {"status": "completed", "cases": case_ids, "config_sha256": config_hash,
                       "split_sha256": split_hash, "checkpoint_sha256": checkpoint_hash,
                       "official_commit": config["official_commit"], "metrics": metrics,
                       "metrics_sha256": sha(OUTPUT / "official_output" / "metrics.json")}
            write_json(OUTPUT / "summary.json", summary)
            log(f"aggregated_metrics={json.dumps(metrics, ensure_ascii=False, sort_keys=True)}")
            log("status=completed")


if __name__ == "__main__":
    main()
