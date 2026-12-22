"""Train a two-class torchvision Faster R-CNN on all locked MONKEY train cases.

The post-training patch evaluation is a train-set diagnostic, not official FROC.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_320_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from evaluate_predictions import match_coordinates


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "fasterrcnn_baseline.json"
IMPROVED_CONFIG = ROOT / "configs" / "fasterrcnn_horizontal_flip.json"
PATCH_CONFIG = ROOT / "configs" / "training_full.json"
SPLIT = ROOT / "configs" / "splits" / "monkey_public_v1.json"
PREPARED = ROOT / "results" / "training_examples" / "summary.json"
OUTPUT = ROOT / "results" / "fasterrcnn_baseline"
LOG = ROOT / "docs" / "fasterrcnn_baseline.log"
REPRODUCTIONS = ROOT / "results" / "reproductions"
CLASSES = {1: "lymphocytes", 2: "monocytes"}
RADII_MM = {1: 0.004, 2: 0.005, 0: 0.005}
MIN_BOX_SIDE_PX = 4


def active_boxes(target: np.ndarray) -> np.ndarray:
    return ((target[:, 5] > 0)
            & (target[:, 2] - target[:, 0] >= MIN_BOX_SIDE_PX)
            & (target[:, 3] - target[:, 1] >= MIN_BOX_SIDE_PX))


class Patches(Dataset):
    def __init__(self, case_entries: list[dict], horizontal_flip_probability: float = 0.0):
        self.samples: list[tuple[str, np.ndarray, np.ndarray]] = []
        self.box_counts = {name: 0 for name in CLASSES.values()}
        self.horizontal_flip_probability = horizontal_flip_probability
        self.augment = True
        for entry in case_entries:
            path = ROOT / entry["archive"]
            if sha256(path.read_bytes()).hexdigest() != entry["archive_sha256"]:
                raise ValueError(f"Archive checksum mismatch: {path}")
            with np.load(path, allow_pickle=False) as archive:
                images = archive["images"]
                targets = archive["targets"]
            if images.shape != (16, 128, 128, 3) or targets.shape != (16, 1000, 6):
                raise ValueError(f"Unexpected patch shape for {entry['case_id']}: {images.shape}, {targets.shape}")
            for image, target in zip(images, targets):
                active = active_boxes(target)
                labels = target[active, 4]
                if not set(np.unique(labels).tolist()) <= {1, 2}:
                    raise ValueError(f"Unexpected label for {entry['case_id']}")
                for code, name in CLASSES.items():
                    self.box_counts[name] += int(np.count_nonzero(labels == code))
                self.samples.append((entry["case_id"], image, target))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict]:
        _, image, target = self.samples[index]
        active = active_boxes(target)
        boxes = torch.from_numpy(target[active, :4].astype(np.float32))
        labels = torch.from_numpy(target[active, 4].astype(np.int64))
        flip = (self.augment and self.horizontal_flip_probability > 0
                and torch.rand(()).item() < self.horizontal_flip_probability)
        if flip:
            image = image[:, ::-1, :]
            if boxes.numel():
                original_x = boxes[:, [0, 2]].clone()
                boxes[:, 0] = image.shape[1] - original_x[:, 1]
                boxes[:, 2] = image.shape[1] - original_x[:, 0]
        if boxes.numel() and (torch.any(boxes[:, 2:] <= boxes[:, :2]) or torch.any(boxes < 0)):
            raise ValueError(f"Invalid boxes in patch {index}")
        tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float().div_(255)
        return tensor, {"boxes": boxes, "labels": labels}


def collate(batch: list[tuple[torch.Tensor, dict]]) -> tuple[list[torch.Tensor], list[dict]]:
    return [item[0] for item in batch], [item[1] for item in batch]


def load_inputs(config: dict, run_config_path: Path) -> tuple[Patches, dict]:
    split_bytes = SPLIT.read_bytes()
    train_ids = json.loads(split_bytes)["train"]
    if len(train_ids) != 57 or len(set(train_ids)) != 57:
        raise ValueError("Locked split must have 57 unique train cases")
    patch_config_bytes = PATCH_CONFIG.read_bytes()
    patch_config = json.loads(patch_config_bytes)
    if [item["id"] for item in patch_config["cases"]] != train_ids:
        raise ValueError("Patch config must contain all 57 train cases in split order")
    if patch_config["batches_per_case"] != 16 or patch_config["batch_size"] != 1:
        raise ValueError("Expected 16 patches per case")
    if patch_config["patch_size_px"] != 128 or patch_config["spacing_um_per_px"] != 0.5:
        raise ValueError("Expected 128 px patches at 0.5 micrometres per pixel")
    prepared_bytes = PREPARED.read_bytes()
    prepared = json.loads(prepared_bytes)
    entries = prepared["cases"]
    if prepared["config_sha256"] != sha256(patch_config_bytes).hexdigest():
        raise ValueError("Patch preparation was not run with full training config")
    if prepared["split_sha256"] != sha256(split_bytes).hexdigest():
        raise ValueError("Patch preparation split checksum mismatch")
    if [item["case_id"] for item in entries] != train_ids:
        raise ValueError("Prepared archives must cover all 57 train cases in order")
    dataset = Patches(entries, config.get("horizontal_flip_probability", 0.0))
    if len(dataset) != 912:
        raise ValueError(f"Expected 912 patches, got {len(dataset)}")
    provenance = {
        "config_sha256": sha256(run_config_path.read_bytes()).hexdigest(),
        "split_sha256": sha256(split_bytes).hexdigest(),
        "patch_config_sha256": sha256(patch_config_bytes).hexdigest(),
        "prepared_summary_sha256": sha256(prepared_bytes).hexdigest(),
    }
    return dataset, provenance


def build_model(config: dict) -> torch.nn.Module:
    if config["model"] != "fasterrcnn_mobilenet_v3_large_320_fpn":
        raise ValueError("Unsupported model")
    if config["weights"] != "FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1":
        raise ValueError("Unsupported weights")
    os.environ["TORCH_HOME"] = str(OUTPUT / "torch_cache")
    model = fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1,
        weights_backbone=None,
        trainable_backbone_layers=config["trainable_backbone_layers"],
        min_size=config["image_size_px"],
        max_size=config["image_size_px"],
        rpn_pre_nms_top_n_train=config["rpn_pre_nms_top_n_train"],
        rpn_post_nms_top_n_train=config["rpn_post_nms_top_n_train"],
        box_batch_size_per_image=config["box_batch_size_per_image"],
        box_detections_per_img=config["box_detections_per_img"],
        box_score_thresh=0.01,
    )
    predictor = model.roi_heads.box_predictor
    model.roi_heads.box_predictor = FastRCNNPredictor(
        predictor.cls_score.in_features, config["num_classes_including_background"]
    )
    weights_path = OUTPUT / "torch_cache" / "hub" / "checkpoints" / "fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth"
    if sha256(weights_path.read_bytes()).hexdigest() != config["weights_sha256"]:
        raise ValueError("Pretrained weights checksum mismatch")
    return model


def evaluate_train_patches(model: torch.nn.Module, dataset: Patches, config: dict, device: torch.device) -> dict:
    model.eval()
    dataset.augment = False
    counts = {name: {str(t): {"tp": 0, "fp": 0, "fn": 0} for t in config["score_thresholds"]}
              for name in [*CLASSES.values(), "inflammatory-cells"]}
    if not 1 <= config["evaluation_patches_per_case"] <= 16 or len(dataset) % 16:
        raise ValueError("Invalid evaluation patch count or dataset length")
    patch_indices = [i * 16 + j for i in range(len(dataset) // 16)
                     for j in range(config["evaluation_patches_per_case"])]
    spacing_mm = 0.0005
    with torch.inference_mode():
        for index in patch_indices:
            image, target = dataset[index]
            output = model([image.to(device)])[0]
            boxes = output["boxes"].cpu().numpy()
            labels = output["labels"].cpu().numpy()
            scores = output["scores"].cpu().numpy()
            gt_boxes = target["boxes"].numpy()
            gt_labels = target["labels"].numpy()
            for code, name in ((1, "lymphocytes"), (2, "monocytes"), (0, "inflammatory-cells")):
                gt_mask = np.ones(len(gt_boxes), dtype=bool) if code == 0 else gt_labels == code
                pred_mask = np.ones(len(boxes), dtype=bool) if code == 0 else labels == code
                gt = [((box[0] + box[2]) / 2 * spacing_mm,
                       (box[1] + box[3]) / 2 * spacing_mm, None) for box in gt_boxes[gt_mask]]
                pred = [((box[0] + box[2]) / 2 * spacing_mm,
                         (box[1] + box[3]) / 2 * spacing_mm, float(score))
                        for box, score in zip(boxes[pred_mask], scores[pred_mask])]
                matches, _, unmatched = match_coordinates(gt, pred, RADII_MM[code])
                for threshold in config["score_thresholds"]:
                    selected = counts[name][str(threshold)]
                    tp = sum(pred[item["prediction_index"]][2] > threshold for item in matches)
                    fp = sum(pred[i][2] > threshold for i in unmatched)
                    selected["tp"] += tp
                    selected["fp"] += fp
                    selected["fn"] += len(gt) - tp
    for by_threshold in counts.values():
        for values in by_threshold.values():
            tp, fp, fn = (values[key] for key in ("tp", "fp", "fn"))
            values["precision"] = tp / (tp + fp) if tp + fp else 0.0
            values["recall"] = tp / (tp + fn) if tp + fn else 0.0
    return {"scope": "train_patches_only", "patches": len(patch_indices), "metrics": counts}


def load_run_config(path: Path) -> tuple[dict, Path, Path]:
    baseline = json.loads(CONFIG.read_text(encoding="utf-8"))
    if path.resolve() == CONFIG.resolve():
        return baseline, OUTPUT, LOG
    if path.resolve() != IMPROVED_CONFIG.resolve():
        raise ValueError("Use a pinned training config")
    experiment = json.loads(IMPROVED_CONFIG.read_text(encoding="utf-8"))
    expected_keys = {"description", "base_config", "base_config_sha256",
                     "horizontal_flip_probability", "output_dir", "log_path"}
    if set(experiment) != expected_keys:
        raise ValueError("Improved experiment must change only horizontal flip probability")
    if experiment["base_config"] != str(CONFIG.relative_to(ROOT)).replace("\\", "/"):
        raise ValueError("Unexpected baseline config path")
    if sha256(CONFIG.read_bytes()).hexdigest() != experiment["base_config_sha256"]:
        raise ValueError("Baseline config changed since the experiment was frozen")
    if experiment["horizontal_flip_probability"] != 0.5:
        raise ValueError("Expected the frozen 0.5 horizontal flip probability")
    if (experiment["output_dir"] != "results/fasterrcnn_horizontal_flip"
            or experiment["log_path"] != "docs/fasterrcnn_horizontal_flip.log"):
        raise ValueError("Unexpected improved experiment output paths")
    return ({**baseline, "horizontal_flip_probability": 0.5},
            ROOT / experiment["output_dir"], ROOT / experiment["log_path"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--run-dir", type=Path,
                        help="Write a fresh run under results/reproductions/ instead of replacing the frozen run")
    args = parser.parse_args()
    config, output, log_path = load_run_config(args.config)
    if args.run_dir is not None:
        output = args.run_dir.resolve()
        if not output.is_relative_to(REPRODUCTIONS.resolve()) or output == REPRODUCTIONS.resolve():
            raise ValueError("--run-dir must be a child of results/reproductions/")
        if output.exists():
            raise FileExistsError(f"Choose a new --run-dir: {output}")
        log_path = output / "train.log"
    if config["epochs"] < 1 or config["batch_size"] != 1:
        raise ValueError("Expected at least one epoch and batch size 1")
    if config["num_classes_including_background"] != 3 or config["score_thresholds"] != [0.4, 0.9]:
        raise ValueError("Expected two target classes and pinned score thresholds")
    if config["min_box_side_px"] != MIN_BOX_SIDE_PX:
        raise ValueError("Expected the MONKEY adapter minimum box side of 4 px")
    dataset, provenance = load_inputs(config, args.config)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable; full baseline requires GPU")
    device = torch.device("cuda")
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    output.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", encoding="utf-8")
    started_utc = datetime.now(timezone.utc).isoformat()
    run_start = time.monotonic()

    def log(message: str) -> None:
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    try:
        log(f"started_utc={started_utc}")
        log(f"torch={torch.__version__} torchvision={torchvision.__version__} python={platform.python_version()}")
        log(f"gpu={torch.cuda.get_device_name(0)} cuda={torch.version.cuda}")
        log(f"provenance={json.dumps(provenance, sort_keys=True)}")
        log(f"train_cases=57 train_patches={len(dataset)} boxes={dataset.box_counts}")
        log(f"model={config['model']} weights={config['weights']} seed={config['seed']} epochs={config['epochs']}")
        log(f"horizontal_flip_probability={config.get('horizontal_flip_probability', 0.0)}")
        model = build_model(config).to(device)
        log(f"pretrained_weights_sha256={config['weights_sha256']}")
        optimizer = torch.optim.SGD(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=config["learning_rate"], momentum=config["momentum"],
            weight_decay=config["weight_decay"],
        )
        generator = torch.Generator().manual_seed(config["seed"])
        loader = DataLoader(dataset, batch_size=1, shuffle=True, generator=generator,
                            num_workers=0, collate_fn=collate)
        scaler = torch.amp.GradScaler("cuda")
        history = []
        for epoch in range(1, config["epochs"] + 1):
            model.train()
            loss_sum = 0.0
            component_sums: dict[str, float] = {}
            epoch_start = time.monotonic()
            for step, (images, targets) in enumerate(loader, 1):
                images = [image.to(device) for image in images]
                targets = [{name: value.to(device) for name, value in target.items()}
                           for target in targets]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    losses = model(images, targets)
                    total = sum(losses.values())
                if not bool(torch.isfinite(total)):
                    raise ValueError(f"Nonfinite loss at epoch={epoch} step={step}")
                scaler.scale(total).backward()
                scaler.step(optimizer)
                scaler.update()
                loss_sum += float(total.detach())
                for name, value in losses.items():
                    component_sums[name] = component_sums.get(name, 0.0) + float(value.detach())
                if step == 1 or step % 50 == 0 or step == len(loader):
                    log(f"epoch={epoch} step={step}/{len(loader)} loss={float(total.detach()):.6f} elapsed_s={time.monotonic()-epoch_start:.1f}")
            record = {"epoch": epoch, "train_loss": loss_sum / len(loader),
                      "loss_components": {name: value / len(loader) for name, value in component_sums.items()},
                      "seconds": time.monotonic() - epoch_start}
            history.append(record)
            log(f"epoch={epoch} mean_train_loss={record['train_loss']:.6f} components={record['loss_components']}")
        checkpoint = output / "model.pt"
        torch.save({"model_state": model.cpu().state_dict(), "config": config,
                    "provenance": provenance, "history": history}, checkpoint)
        model.to(device)
        log(f"checkpoint={checkpoint.relative_to(ROOT)} sha256={sha256(checkpoint.read_bytes()).hexdigest()}")
        diagnostics = evaluate_train_patches(model, dataset, config, device)
        summary = {"status": "completed", "model": config["model"], "weights": config["weights"],
                   "started_utc": started_utc, "finished_utc": datetime.now(timezone.utc).isoformat(),
                   "total_seconds": time.monotonic() - run_start,
                   "train_cases": 57, "train_patches": len(dataset), "train_boxes": dataset.box_counts,
                   "history": history, "train_diagnostics": diagnostics,
                   "checkpoint": str(checkpoint.relative_to(ROOT)),
                   "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
                   "provenance": provenance, "gpu": torch.cuda.get_device_name(0),
                   "torch": torch.__version__, "torchvision": torchvision.__version__}
        (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        log(f"train_diagnostics={json.dumps(diagnostics, sort_keys=True)}")
        log(f"finished_utc={summary['finished_utc']} total_seconds={summary['total_seconds']:.1f}")
        log("status=completed")
    finally:
        log_file.close()


if __name__ == "__main__":
    main()
