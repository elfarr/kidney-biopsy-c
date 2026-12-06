"""Export reproducible two-class MONKEY training patches from annotated ROIs.

The pinned MONKEY notebook supplies the sampler configuration. This script
changes its single-class labels to lymphocytes and monocytes, then stores the
BatchIterator arrays without requiring Detectron2.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np
import yaml
from wholeslidedata.iterators import create_batch_iterator

from run_monkey_baseline import load_official_config, NOTEBOOK_SHA256, OFFICIAL_COMMIT


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "training_examples.json"
SPLIT_PATH = ROOT / "configs" / "splits" / "monkey_public_v1.json"
CLASS_IDS = {"lymphocytes": 1, "monocytes": 2}


def positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def load_settings(path: Path, case_id: str | None = None) -> tuple[dict, str, str]:
    config_bytes = path.read_bytes()
    config = json.loads(config_bytes)
    positive_int(config["seed"], "seed")
    positive_int(config["batch_size"], "batch_size")
    positive_int(config["batches_per_case"], "batches_per_case")
    positive_int(config["patch_size_px"], "patch_size_px")
    spacing = config["spacing_um_per_px"]
    if isinstance(spacing, bool) or not isinstance(spacing, (int, float)) or not 0 < spacing <= 10:
        raise ValueError("spacing_um_per_px must be a positive number no greater than 10")
    cases = config["cases"]
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases must be a nonempty list")
    ids = [item["id"] for item in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("case IDs must be unique")
    split_bytes = SPLIT_PATH.read_bytes()
    train_ids = set(json.loads(split_bytes)["train"])
    if not set(ids) <= train_ids:
        raise ValueError(f"Only train cases are allowed: {sorted(set(ids) - train_ids)}")
    if case_id is not None and case_id not in ids:
        raise ValueError(f"Case {case_id} is absent from {path}")
    for item in cases:
        if case_id is not None and item["id"] != case_id:
            continue
        yaml_path = ROOT / item["training_yaml"]
        pairs = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))["training"]
        if len(pairs) != 1:
            raise ValueError(f"{item['id']}: expected one WSI/annotation pair in {yaml_path}")
        for role in ("wsi", "wsa"):
            source = Path(pairs[0][role]["path"])
            if not source.is_file() or item["id"] not in source.name:
                raise ValueError(f"{item['id']}: missing or mismatched {role}: {source}")
    return config, sha256(config_bytes).hexdigest(), sha256(split_bytes).hexdigest()


def cache_key(item: dict, config: dict) -> str:
    """Key one archive to its sampler settings, annotation and WSI identity."""
    yaml_path = ROOT / item["training_yaml"]
    pair = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))["training"][0]
    slide = Path(pair["wsi"]["path"])
    annotation = Path(pair["wsa"]["path"])
    identity = {
        "case_id": item["id"],
        "training_yaml": item["training_yaml"],
        "yaml_sha256": sha256(yaml_path.read_bytes()).hexdigest(),
        "annotation_sha256": sha256(annotation.read_bytes()).hexdigest(),
        "slide_size": slide.stat().st_size,
        "slide_mtime_ns": slide.stat().st_mtime_ns,
        "settings": {name: config[name] for name in (
            "seed", "batch_size", "batches_per_case", "patch_size_px", "spacing_um_per_px"
        )},
        "official_notebook_sha256": NOTEBOOK_SHA256,
    }
    return sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()


def export_or_reuse_case(item: dict, config: dict, output_dir: Path) -> dict:
    key = cache_key(item, config)
    metadata = output_dir / f"{item['id']}.json"
    if metadata.is_file():
        cached = json.loads(metadata.read_text(encoding="utf-8"))
        entry = cached.get("entry")
        if cached.get("cache_key") == key and entry and entry.get("case_id") == item["id"]:
            archive = ROOT / entry["archive"]
            if archive.is_file() and sha256(archive.read_bytes()).hexdigest() == entry["archive_sha256"]:
                print(f"reused {item['id']}: {entry['patches']} patches", flush=True)
                return entry
    entry = export_case(item, config, output_dir)
    metadata.write_text(json.dumps({"cache_key": key, "entry": entry}, indent=2) + "\n", encoding="utf-8")
    print(f"exported {item['id']}: {entry['patches']} patches", flush=True)
    return entry


def iterator_config(yaml_path: Path, config: dict) -> dict:
    user_config = deepcopy(load_official_config())
    default = user_config["wholeslidedata"]["default"]
    default["yaml_source"] = str(yaml_path)
    default["image_backend"] = "tiffslide"
    default["labels"] = {"ROI": 0, **CLASS_IDS}
    default["batch_shape"]["batch_size"] = config["batch_size"]
    default["batch_shape"]["spacing"] = config["spacing_um_per_px"]
    default["batch_shape"]["shape"] = [config["patch_size_px"], config["patch_size_px"], 3]
    default["patch_label_sampler"]["detection_labels"] = list(CLASS_IDS)
    default["seed"] = config["seed"]
    return user_config


def export_case(item: dict, config: dict, output_dir: Path) -> dict:
    case_id = item["id"]
    batch_size = config["batch_size"]
    patch_size = config["patch_size_px"]
    batches = config["batches_per_case"]
    user_config = iterator_config(ROOT / item["training_yaml"], config)
    image_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []
    sample_points: list[list[float]] = []

    with create_batch_iterator(
        user_config=user_config, mode="training", cpus=1, number_of_batches=batches
    ) as iterator:
        for _ in range(batches):
            x_batch, y_batch, info = next(iterator)
            if x_batch.shape != (batch_size, patch_size, patch_size, 3):
                raise ValueError(f"{case_id}: unexpected image shape {x_batch.shape}")
            if y_batch.ndim != 3 or y_batch.shape[0] != batch_size or y_batch.shape[2] != 6:
                raise ValueError(f"{case_id}: unexpected target shape {y_batch.shape}")
            images = x_batch.astype(np.uint8, copy=False)
            targets = np.asarray(y_batch)
            active = targets[:, :, 5] > 0
            labels = set(np.unique(targets[:, :, 4][active]).tolist())
            if not labels <= set(CLASS_IDS.values()):
                raise ValueError(f"{case_id}: unexpected class IDs {sorted(labels)}")
            boxes = targets[:, :, :4][active]
            if len(boxes) and (
                np.any(boxes[:, :2] < 0)
                or np.any(boxes[:, 2:] > patch_size)
                or np.any(boxes[:, 2:] <= boxes[:, :2])
            ):
                raise ValueError(f"{case_id}: invalid patch-local boxes")
            references = info["sample_references"]
            if len(references) != batch_size:
                raise ValueError(f"{case_id}: expected {batch_size} sample references")
            sample_points.extend([list(ref["point"]) for ref in references])
            image_parts.append(images.copy())
            target_parts.append(targets.copy())

    images = np.concatenate(image_parts)
    targets = np.concatenate(target_parts)
    active = targets[:, :, 5] > 0
    counts = {name: int(np.count_nonzero(targets[:, :, 4][active] == code))
              for name, code in CLASS_IDS.items()}
    output = output_dir / f"{case_id}.npz"
    np.savez_compressed(
        output,
        images=images,
        targets=targets,
        sample_points=np.asarray(sample_points, dtype=float),
    )
    return {
        "case_id": case_id,
        "source_yaml": item["training_yaml"],
        "archive": str(output.relative_to(ROOT)),
        "archive_sha256": sha256(output.read_bytes()).hexdigest(),
        "patches": int(images.shape[0]),
        "images_shape": list(images.shape),
        "targets_shape": list(targets.shape),
        "boxes_by_class": counts,
        "first_patch_sha256": sha256(images[0].tobytes()).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--case-id", help="Export one available case without writing a partial summary")
    args = parser.parse_args()
    config, config_hash, split_hash = load_settings(args.config, args.case_id)
    output_dir = ROOT / "results" / "training_examples"
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.case_id is not None:
        item = next(item for item in config["cases"] if item["id"] == args.case_id)
        print(json.dumps(export_or_reuse_case(item, config, output_dir), ensure_ascii=False))
        return
    cases = [export_or_reuse_case(item, config, output_dir) for item in config["cases"]]
    summary = {
        "config": str(args.config.resolve()),
        "config_sha256": config_hash,
        "split_sha256": split_hash,
        "official_commit": OFFICIAL_COMMIT,
        "official_training_notebook_sha256": NOTEBOOK_SHA256,
        "python": platform.python_version(),
        "versions": {name: version(name) for name in ("wholeslidedata", "tiffslide", "numpy")},
        "backend": "tiffslide",
        "iterator": "wholeslidedata.BatchIterator",
        "class_ids": CLASS_IDS,
        "seed": config["seed"],
        "batch_size": config["batch_size"],
        "batches_per_case": config["batches_per_case"],
        "patch_size_px": config["patch_size_px"],
        "spacing_um_per_px": config["spacing_um_per_px"],
        "cases": cases,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
