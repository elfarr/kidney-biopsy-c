"""Run one reproducible MONKEY tutorial batch for a single case."""

from __future__ import annotations

from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
import platform
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
import yaml
from wholeslidedata.iterators import create_batch_iterator

from prepare_monkey_sample import OFFICIAL_COMMIT, PROJECT_ROOT, get


SAMPLE_ID = "D_P000019"
SEED = 42
NOTEBOOK_SHA256 = "89d900f0f7cc36eadbb0729405be89e4133b248298dc021fa0daf673a73b5b43"
DATA_DIR = PROJECT_ROOT / "data" / "sample"
OUTPUT_DIR = PROJECT_ROOT / "results" / "baseline_one_case"


def load_official_config() -> dict:
    notebook_path = DATA_DIR / "_official" / "2_training.ipynb"
    if not notebook_path.is_file():
        url = f"https://codeload.github.com/computationalpathologygroup/monkey-challenge/zip/{OFFICIAL_COMMIT}"
        archive = ZipFile(BytesIO(get(url).content))
        member = next(name for name in archive.namelist() if name.endswith("/algorithm-tutorial/2_training.ipynb"))
        content = archive.read(member)
        if sha256(content).hexdigest() != NOTEBOOK_SHA256:
            raise ValueError("Official notebook hash mismatch")
        notebook_path.parent.mkdir(parents=True, exist_ok=True)
        notebook_path.write_bytes(content)
    content = notebook_path.read_bytes()
    if sha256(content).hexdigest() != NOTEBOOK_SHA256:
        raise ValueError("Cached official notebook hash mismatch")
    notebook = json.loads(content)
    scope: dict = {}
    exec("".join(notebook["cells"][5]["source"]), scope)
    return scope["user_config"]


def main() -> None:
    config_path = DATA_DIR / "training.yml"
    if not config_path.is_file():
        raise FileNotFoundError("Run scripts/prepare_monkey_sample.py first")
    training = yaml.safe_load(config_path.read_text(encoding="utf-8"))["training"]
    if len(training) != 1 or any(not Path(item["path"]).is_file() for pair in training for item in pair.values()):
        raise ValueError("Expected exactly one existing XML/TIFF pair in data/sample/training.yml")

    user_config = load_official_config()
    default = user_config["wholeslidedata"]["default"]
    default["yaml_source"] = str(config_path)
    default["image_backend"] = "tiffslide"
    default["batch_shape"]["batch_size"] = 1
    default["seed"] = SEED

    with create_batch_iterator(user_config=user_config, mode="training", cpus=1, number_of_batches=1) as iterator:
        x_batch, y_batch, info = next(iterator)

    if x_batch.shape != (1, 128, 128, 3) or y_batch.shape != (1, 1000, 6):
        raise ValueError(f"Unexpected batch shapes: {x_batch.shape}, {y_batch.shape}")
    boxes = y_batch[0][np.any(y_batch[0] != 0, axis=1)]
    if len(boxes) == 0:
        raise ValueError("Seeded batch has no labeled objects")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    patch = Image.fromarray(x_batch[0].astype(np.uint8))
    overlay = patch.copy()
    draw = ImageDraw.Draw(overlay)
    for x0, y0, x1, y1, *_ in boxes:
        draw.rectangle((int(x0), int(y0), int(x1), int(y1)), outline="#00ffff", width=2)
    patch_path = OUTPUT_DIR / f"{SAMPLE_ID}_patch.png"
    overlay_path = OUTPUT_DIR / f"{SAMPLE_ID}_boxes.png"
    patch.save(patch_path)
    overlay.save(overlay_path)

    reference = info["sample_references"][0]
    result = {
        "sample_id": SAMPLE_ID,
        "official_commit": OFFICIAL_COMMIT,
        "backend": "tiffslide",
        "iterator": "wholeslidedata.BatchIterator",
        "versions": {
            "python": platform.python_version(),
            "wholeslidedata": version("wholeslidedata"),
            "tiffslide": version("tiffslide"),
            "numpy": version("numpy"),
            "tifffile": version("tifffile"),
            "imagecodecs": version("imagecodecs"),
        },
        "seed": SEED,
        "image_shape": list(x_batch.shape),
        "target_shape": list(y_batch.shape),
        "labeled_boxes": len(boxes),
        "first_box": boxes[0].tolist(),
        "sample_point": list(reference["point"]),
        "patch_sha256": sha256(x_batch.tobytes()).hexdigest(),
        "targets_sha256": sha256(y_batch.tobytes()).hexdigest(),
        "patch": str(patch_path.relative_to(PROJECT_ROOT)),
        "overlay": str(overlay_path.relative_to(PROJECT_ROOT)),
    }
    result_path = OUTPUT_DIR / f"{SAMPLE_ID}_run.json"
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
