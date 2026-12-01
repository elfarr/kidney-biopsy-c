"""Create or verify a fixed, case-level split of public MONKEY training data."""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "scan_mapping.md"
OUTPUT = ROOT / "configs" / "splits" / "monkey_public_v1.json"
CASE_ROW = re.compile(r"^\| `([A-D]_P\d{6})` \|")
SEED = 42
TARGETS = {"train": 57, "validation": 12, "test": 12}
LOCKED_TRAIN = {"D_P000003", "D_P000019"}


def source_cases(path: Path) -> list[str]:
    cases = [match.group(1) for line in path.read_text(encoding="utf-8").splitlines()
             if (match := CASE_ROW.match(line))]
    if len(cases) != 81 or len(set(cases)) != 81:
        raise ValueError(f"Expected 81 unique case IDs in {path}, found {len(cases)} rows")
    return sorted(cases)


def proportional_counts(total: int, sizes: dict[str, int]) -> dict[str, int]:
    """Use largest remainders, breaking ties by center letter."""
    population = sum(sizes.values())
    base = {center: total * size // population for center, size in sizes.items()}
    remaining = total - sum(base.values())
    order = sorted(sizes, key=lambda center: (-(total * sizes[center] % population), center))
    for center in order[:remaining]:
        base[center] += 1
    return base


def make_manifest(cases: list[str]) -> dict:
    groups: dict[str, list[str]] = defaultdict(list)
    for case in cases:
        groups[case[0]].append(case)
    if set(groups) != set("ABCD") or not LOCKED_TRAIN <= set(cases):
        raise ValueError("Expected centers A–D and both previously inspected cases")

    train_quota = proportional_counts(TARGETS["train"], {center: len(ids) for center, ids in groups.items()})
    validation_quota = proportional_counts(
        TARGETS["validation"],
        {center: len(ids) - train_quota[center] for center, ids in groups.items()},
    )
    splits: dict[str, list[str]] = {name: [] for name in TARGETS}
    for center in sorted(groups):
        locked = sorted(LOCKED_TRAIN & set(groups[center]))
        ordered = sorted(
            set(groups[center]) - set(locked),
            key=lambda case: (sha256(f"{SEED}:{case}".encode("ascii")).hexdigest(), case),
        )
        train_extra = train_quota[center] - len(locked)
        if train_extra < 0:
            raise ValueError(f"Too many locked training cases in center {center}")
        splits["train"].extend(locked + ordered[:train_extra])
        remaining = ordered[train_extra:]
        splits["validation"].extend(remaining[:validation_quota[center]])
        splits["test"].extend(remaining[validation_quota[center]:])

    for ids in splits.values():
        ids.sort()
    assigned = [case for ids in splits.values() for case in ids]
    if len(assigned) != len(set(assigned)) or set(assigned) != set(cases):
        raise AssertionError("Cases are missing or overlap between splits")
    if {name: len(ids) for name, ids in splits.items()} != TARGETS:
        raise AssertionError("Split sizes differ from the fixed targets")

    center_counts = {
        center: {name: sum(case.startswith(center + "_") for case in ids) for name, ids in splits.items()}
        for center in sorted(groups)
    }
    return {
        "meta": {
            "name": "monkey_public_v1",
            "source": "docs/scan_mapping.md",
            "source_snapshot_date": "2026-11-19",
            "unit": "case_id",
            "scope": "internal split of public MONKEY training cases; not official challenge validation/test",
            "method": "SHA-256 order of seed:case_id within each center; largest-remainder center quotas",
            "seed": SEED,
            "target_counts": TARGETS,
            "center_counts": center_counts,
            "locked_train": sorted(LOCKED_TRAIN),
            "case_ids_sha256": sha256(("\n".join(cases) + "\n").encode("ascii")).hexdigest(),
        },
        **splits,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check that the saved manifest matches the source table")
    args = parser.parse_args()
    manifest = make_manifest(source_cases(SOURCE))
    if args.check:
        saved = json.loads(OUTPUT.read_text(encoding="utf-8"))
        if saved != manifest:
            raise SystemExit(f"Split manifest differs from {SOURCE}: {OUTPUT}")
        print(f"Verified {OUTPUT}: 57 train, 12 validation, 12 test; no overlapping case IDs")
    else:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {OUTPUT}: 57 train, 12 validation, 12 test")


if __name__ == "__main__":
    main()
