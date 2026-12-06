"""Prepare every case in the locked MONKEY train split with resumable downloads."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "configs" / "splits" / "monkey_public_v1.json"
PREPARE = ROOT / "scripts" / "prepare_monkey_sample.py"
LOG_DIR = ROOT / "results" / "train_data_preparation"


def data_dir(case_id: str) -> Path:
    if case_id == "D_P000003":
        return ROOT / "data" / "inspection" / case_id
    if case_id == "D_P000019":
        return ROOT / "data" / "sample"
    return ROOT / "data" / "train" / case_id


def prepared(case_id: str) -> bool:
    folder = data_dir(case_id)
    return all(path.is_file() for path in (
        folder / "training.yml",
        folder / "images" / f"{case_id}_PAS_CPG.tif",
        folder / "annotations_polygon" / f"{case_id}_polygon.xml",
        folder / "annotations" / f"{case_id}_lymphocytes.json",
        folder / "annotations" / f"{case_id}_monocytes.json",
    ))


def prepare_one(case_id: str, workers: int) -> dict:
    start = time.monotonic()
    log = LOG_DIR / f"{case_id}.log"
    cmd = [
        sys.executable, "-X", "utf8", str(PREPARE),
        "--sample-id", case_id, "--data-dir", str(data_dir(case_id)),
        "--workers", str(workers),
    ]
    with log.open("w", encoding="utf-8") as output:
        result = subprocess.run(cmd, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
    return {
        "case_id": case_id,
        "success": result.returncode == 0 and prepared(case_id),
        "seconds": round(time.monotonic() - start, 1),
        "log": str(log.relative_to(ROOT)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--workers-per-slide", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="Prepare at most this many missing cases")
    args = parser.parse_args()
    if args.concurrency < 1 or args.workers_per_slide < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Concurrency, workers per slide and limit must be positive")

    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    case_ids = split["train"]
    if len(case_ids) != 57 or len(case_ids) != len(set(case_ids)):
        raise ValueError("Expected 57 unique train cases in locked split")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ready = [case_id for case_id in case_ids if prepared(case_id)]
    missing = [case_id for case_id in case_ids if not prepared(case_id)]
    if args.limit is not None:
        missing = missing[:args.limit]
    print(f"ready={len(ready)} missing_selected={len(missing)} total_train={len(case_ids)}", flush=True)

    results = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {pool.submit(prepare_one, case_id, args.workers_per_slide): case_id for case_id in missing}
        for future in as_completed(futures):
            case_id = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {"case_id": case_id, "success": False, "error": repr(exc)}
            results.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)

    summary = {
        "split": str(SPLIT.relative_to(ROOT)),
        "train_cases": len(case_ids),
        "ready_before": len(ready),
        "attempted": len(missing),
        "succeeded": sum(bool(item["success"]) for item in results),
        "failed": [item["case_id"] for item in results if not item["success"]],
        "ready_after": sum(prepared(case_id) for case_id in case_ids),
        "results": sorted(results, key=lambda item: item["case_id"]),
    }
    (LOG_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"ready_after={summary['ready_after']}/{len(case_ids)} failed={summary['failed']}", flush=True)
    if summary["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
