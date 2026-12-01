"""Run the unmodified MONKEY evaluator on its example case with synthetic outputs."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from importlib.metadata import version
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback


ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "results" / "official-git" / "evaluation"
WORK = ROOT / "results" / "official_eval_examples"
SPACING_UM = 0.24199951445730394  # evaluate.py: SPACING_LEVEL0
CASE_ID = "A_P000001"
CELL_TYPES = ("lymphocytes", "monocytes", "inflammatory-cells")
OFFICIAL_COMMIT = "39ac881a2877e5f3ecab99b1ae6993bbe38f837b"
EVALUATOR_SHA256_LF = "ebb490d08ab15e580e39eb8be662449d5537c5e164cd2efac57830fe08011f8e"


class SequentialPool:
    """Run the one example job without Windows multiprocessing path resets."""

    def __init__(self, processes: int):
        self.processes = processes

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, exc_traceback):
        return False

    def map(self, function, jobs):
        return [function(job) for job in jobs]


def prepare_examples() -> dict:
    commit = subprocess.run(["git", "-C", str(OFFICIAL.parent), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    if commit != OFFICIAL_COMMIT:
        raise ValueError(f"Expected official commit {OFFICIAL_COMMIT}, found {commit}")
    evaluator_source = OFFICIAL / "evaluate.py"
    normalized_hash = sha256(evaluator_source.read_text(encoding="utf-8")
                             .replace("\r\n", "\n").encode("utf-8")).hexdigest()
    if normalized_hash != EVALUATOR_SHA256_LF:
        raise ValueError(f"Unexpected evaluator source hash: {normalized_hash}")
    source = OFFICIAL / "test" / "predictions.json"
    manifest = json.loads(source.read_text(encoding="utf-8"))
    if len(manifest) != 1 or manifest[0]["pk"] != CASE_ID:
        raise ValueError("Expected the official A_P000001 example job")
    input_dir = WORK / "input"
    ground_truth_dir = WORK / "ground_truth"
    output_dir = WORK / "output"
    prediction_dir = input_dir / CASE_ID / "output"
    for directory in (input_dir, ground_truth_dir, output_dir, prediction_dir):
        directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, input_dir / "predictions.json")

    counts = {}
    for cell_type in CELL_TYPES:
        original = OFFICIAL / "ground_truth" / f"{CASE_ID}_{cell_type}.json"
        gt = json.loads(original.read_text(encoding="utf-8"))
        if gt.get("name") != cell_type or not gt.get("rois") or gt.get("area_rois", 0) <= 0:
            raise ValueError(f"Unexpected official GT schema: {original}")
        # The bundled example GT stores pixel points, while evaluate.py sets GT_MM=True.
        # Convert only point coordinates; area_rois remains in square pixels for its formula.
        for item in gt["points"]:
            item["point"] = [coordinate * SPACING_UM / 1000 for coordinate in item["point"][:2]]
        (ground_truth_dir / original.name).write_text(
            json.dumps(gt, indent=2) + "\n", encoding="utf-8")

        selected = gt["points"][::20]
        predictions = []
        for index, item in enumerate(selected):
            x, y = item["point"]
            predictions.append({"name": f"Point {index}", "point": [x + 0.001, y, SPACING_UM],
                                "probability": 0.95 if index % 2 == 0 else 0.6})
        for offset, confidence in enumerate((0.2, 0.5, 0.99), start=1):
            predictions.append({"name": f"False positive {offset}",
                                "point": [offset * 0.01, offset * 0.01, SPACING_UM],
                                "probability": confidence})
        result = {"name": cell_type, "type": "Multiple points",
                  "version": {"major": 1, "minor": 0}, "points": predictions}
        (prediction_dir / f"detected-{cell_type}.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8")
        counts[cell_type] = {"gt": len(gt["points"]), "synthetic_predictions": len(predictions)}

    setup = {
        "case_id": CASE_ID,
        "official_commit": commit,
        "source_evaluate_py_sha256_lf": normalized_hash,
        "source_predictions_json_sha256": sha256(source.read_bytes()).hexdigest(),
        "spacing_um_per_pixel": SPACING_UM,
        "gt_transform": "bundled pixel points to mm; ROI area stays in square pixels",
        "synthetic_predictions": "every 20th GT point +0.001 mm x; alternating confidence 0.95/0.6; three distant false positives",
        "counts": counts,
    }
    (WORK / "setup.json").write_text(json.dumps(setup, indent=2) + "\n", encoding="utf-8")
    return setup


def main() -> None:
    setup = prepare_examples()
    log_path = WORK / "run.log"
    with log_path.open("w", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
        print("Official MONKEY evaluate.py, example case", CASE_ID, flush=True)
        print("Official commit:", setup["official_commit"], flush=True)
        print("Source SHA-256 (LF normalized):", setup["source_evaluate_py_sha256_lf"], flush=True)
        print("Python:", sys.version.split()[0], flush=True)
        print("MONAI:", version("monai"), "PyTorch:", version("torch"), flush=True)
        print("Input preparation:", setup["synthetic_predictions"], flush=True)
        try:
            matplotlib_cache = WORK / "matplotlib_cache"
            matplotlib_cache.mkdir(exist_ok=True)
            os.environ["MPLCONFIGDIR"] = str(matplotlib_cache)
            sys.path.insert(0, str(OFFICIAL))
            spec = spec_from_file_location("official_monkey_evaluate", OFFICIAL / "evaluate.py")
            if spec is None or spec.loader is None:
                raise RuntimeError("Cannot load official evaluator")
            evaluator = module_from_spec(spec)
            spec.loader.exec_module(evaluator)
            evaluator.INPUT_DIRECTORY = WORK / "input"
            evaluator.OUTPUT_DIRECTORY = WORK / "output"
            evaluator.GROUND_TRUTH_DIRECTORY = WORK / "ground_truth"
            evaluator.Pool = SequentialPool
            evaluator.main()
            print("Official evaluation completed successfully", flush=True)
        except Exception:
            traceback.print_exc()
            raise
    print(f"Official metrics: {WORK / 'output' / 'metrics.json'}")
    print(f"Run log: {log_path}")


if __name__ == "__main__":
    main()
