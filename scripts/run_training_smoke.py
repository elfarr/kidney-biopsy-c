"""Run a small, CPU-only two-class MONKEY training smoke test.

This is a point-heatmap model for checking the complete data-to-checkpoint
path. It is not the planned Detectron2 Faster R-CNN baseline.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import platform

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "training_smoke.json"
PREPARED_DIR = ROOT / "results" / "training_examples"
OUTPUT_DIR = ROOT / "results" / "training_smoke"
LOG_PATH = ROOT / "docs" / "training_smoke.log"
SPLIT_PATH = ROOT / "configs" / "splits" / "monkey_public_v1.json"


class TinyPointNet(nn.Module):
    """Two-channel per-pixel logits for lymphocyte and monocyte centers."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 8, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 2, 1),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.layers(image)


def load_config(path: Path) -> tuple[dict, str, str]:
    config_bytes = path.read_bytes()
    config = json.loads(config_bytes)
    if (config["model"], config["optimizer"], config["device"]) != ("TinyPointNet", "Adam", "cpu"):
        raise ValueError("This smoke test supports TinyPointNet, Adam, and CPU only")
    for name in ("seed", "train_patches", "smoke_validation_patches", "epochs", "batch_size"):
        value = config[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    radius = config["heatmap_radius_px"]
    if isinstance(radius, bool) or not isinstance(radius, int) or not 1 <= radius <= 16:
        raise ValueError("heatmap_radius_px must be an integer from 1 to 16")
    for name in ("learning_rate", "positive_weight", "inference_threshold"):
        value = config[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
            raise ValueError(f"{name} must be finite")
    if not 0 < config["learning_rate"] <= 1 or config["positive_weight"] <= 0:
        raise ValueError("learning_rate and positive_weight must be positive")
    if not 0 < config["inference_threshold"] < 1:
        raise ValueError("inference_threshold must be between 0 and 1")

    split_bytes = SPLIT_PATH.read_bytes()
    train_ids = set(json.loads(split_bytes)["train"])
    case_ids = (config["train_case"], config["smoke_validation_case"])
    if case_ids[0] == case_ids[1] or not set(case_ids) <= train_ids:
        raise ValueError("Use two distinct cases from the official train split")
    return config, sha256(config_bytes).hexdigest(), sha256(split_bytes).hexdigest()


def load_case(case_id: str, limit: int, prepared_summary: dict) -> tuple[torch.Tensor, torch.Tensor, dict]:
    entries = {item["case_id"]: item for item in prepared_summary["cases"]}
    if case_id not in entries:
        raise ValueError(f"{case_id}: no prepared archive in summary")
    entry = entries[case_id]
    archive = ROOT / entry["archive"]
    if sha256(archive.read_bytes()).hexdigest() != entry["archive_sha256"]:
        raise ValueError(f"{case_id}: archive checksum differs from preparation summary")
    with np.load(archive, allow_pickle=False) as data:
        images = data["images"][:limit].copy()
        targets = data["targets"][:limit].copy()
    if images.shape != (limit, 128, 128, 3) or targets.shape[0] != limit or targets.shape[2] != 6:
        raise ValueError(f"{case_id}: unexpected array shapes {images.shape}, {targets.shape}")
    active = targets[:, :, 5] > 0
    labels = set(np.unique(targets[:, :, 4][active]).tolist())
    if not labels <= {1.0, 2.0}:
        raise ValueError(f"{case_id}: unexpected labels {labels}")
    counts = {name: int(np.count_nonzero(targets[:, :, 4][active] == code))
              for name, code in (("lymphocytes", 1), ("monocytes", 2))}
    if min(counts.values()) == 0:
        raise ValueError(f"{case_id}: selected patches must contain both classes")
    return (
        torch.from_numpy(images.transpose(0, 3, 1, 2).astype(np.float32) / 255.0),
        torch.from_numpy(targets.astype(np.float32, copy=False)),
        counts,
    )


def center_heatmaps(targets: torch.Tensor, radius: int) -> torch.Tensor:
    n = targets.shape[0]
    maps = torch.zeros((n, 2, 128, 128), dtype=torch.float32)
    for patch_index in range(n):
        for row in targets[patch_index]:
            if row[5] <= 0:
                continue
            class_index = int(row[4].item()) - 1
            if class_index not in (0, 1):
                raise ValueError(f"Unexpected class index {class_index}")
            cx = int(round(((row[0] + row[2]) / 2).item()))
            cy = int(round(((row[1] + row[3]) / 2).item()))
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    x, y = cx + dx, cy + dy
                    if dx * dx + dy * dy <= radius * radius and 0 <= x < 128 and 0 <= y < 128:
                        maps[patch_index, class_index, y, x] = 1.0
    return maps


def mean_loss(model: nn.Module, images: torch.Tensor, maps: torch.Tensor,
              batch_size: int, positive_weight: float) -> float:
    model.eval()
    weighted = 0.0
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            x = images[start:start + batch_size]
            y = maps[start:start + batch_size]
            loss = F.binary_cross_entropy_with_logits(
                model(x), y, pos_weight=torch.tensor(positive_weight)
            )
            weighted += loss.item() * len(x)
    return weighted / len(images)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config, config_hash, split_hash = load_config(args.config)
    prepared_summary = json.loads((PREPARED_DIR / "summary.json").read_text(encoding="utf-8"))
    train_x, train_targets, train_counts = load_case(
        config["train_case"], config["train_patches"], prepared_summary
    )
    val_x, val_targets, val_counts = load_case(
        config["smoke_validation_case"], config["smoke_validation_patches"], prepared_summary
    )
    train_maps = center_heatmaps(train_targets, config["heatmap_radius_px"])
    val_maps = center_heatmaps(val_targets, config["heatmap_radius_px"])

    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model = TinyPointNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    log_lines = [
        f"config_sha256={config_hash}",
        f"split_sha256={split_hash}",
        f"torch={torch.__version__} python={platform.python_version()} device={config['device']} seed={config['seed']}",
        f"model={config['model']} optimizer={config['optimizer']}",
        f"train_case={config['train_case']} patches={len(train_x)} boxes={train_counts}",
        f"smoke_validation_case={config['smoke_validation_case']} patches={len(val_x)} boxes={val_counts}",
    ]
    history = []
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        weighted = 0.0
        for start in range(0, len(train_x), config["batch_size"]):
            x = train_x[start:start + config["batch_size"]]
            y = train_maps[start:start + config["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(
                model(x), y, pos_weight=torch.tensor(config["positive_weight"])
            )
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite training loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            weighted += loss.item() * len(x)
        train_loss = weighted / len(train_x)
        val_loss = mean_loss(
            model, val_x, val_maps, config["batch_size"], config["positive_weight"]
        )
        if not isfinite(train_loss) or not isfinite(val_loss):
            raise ValueError(f"Nonfinite loss at epoch {epoch}")
        history.append({"epoch": epoch, "train_loss": train_loss, "smoke_validation_loss": val_loss})
        log_lines.append(f"epoch={epoch} train_loss={train_loss:.6f} smoke_validation_loss={val_loss:.6f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = OUTPUT_DIR / "model.pt"
    model.eval()
    with torch.no_grad():
        original_logits = model(val_x[:1]).clone()
    torch.save({"model_state": model.state_dict(), "config_sha256": config_hash}, checkpoint_path)
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    reloaded = TinyPointNet()
    reloaded.load_state_dict(saved["model_state"])
    reloaded.eval()
    with torch.no_grad():
        logits = reloaded(val_x[:1])
        probabilities = torch.sigmoid(logits)
        local_max = F.max_pool2d(probabilities, kernel_size=3, stride=1, padding=1)
        peaks = (probabilities >= config["inference_threshold"]) & (probabilities == local_max)
    if saved["config_sha256"] != config_hash or not torch.equal(original_logits, logits):
        raise ValueError("Reloaded checkpoint does not reproduce inference")
    peak_counts = {"lymphocytes": int(peaks[0, 0].sum()), "monocytes": int(peaks[0, 1].sum())}
    checkpoint_hash = sha256(checkpoint_path.read_bytes()).hexdigest()
    log_lines.extend([
        f"checkpoint={checkpoint_path.relative_to(ROOT)} sha256={checkpoint_hash}",
        "checkpoint_reload_match=true",
        f"inference_peak_counts={peak_counts} threshold={config['inference_threshold']}",
        "status=completed",
    ])
    LOG_PATH.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    summary = {
        "config_sha256": config_hash,
        "split_sha256": split_hash,
        "prepared_config_sha256": prepared_summary["config_sha256"],
        "train_case": config["train_case"],
        "smoke_validation_case": config["smoke_validation_case"],
        "train_patches": len(train_x),
        "smoke_validation_patches": len(val_x),
        "train_boxes": train_counts,
        "smoke_validation_boxes": val_counts,
        "epochs": history,
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_reload_match": True,
        "inference_peak_counts": peak_counts,
        "inference_threshold": config["inference_threshold"],
        "torch": torch.__version__,
        "device": "cpu",
    }
    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("\n".join(log_lines))


if __name__ == "__main__":
    main()
