"""Check that each MONKEY case belongs to exactly one data split."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "configs" / "splits" / "monkey_public_v1.json"
DEFAULT_MAPPING = ROOT / "docs" / "scan_mapping.md"
SPLITS = ("train", "validation", "test")
CASE_ID = re.compile(r"[A-D]_P\d{6}\Z")
CASE_ROW = re.compile(r"^\| `([A-D]_P\d{6})` \|")


def check_split(manifest_path: Path, mapping_path: Path) -> tuple[dict[str, int], list[str]]:
    """Return split sizes and any integrity errors, independently of split generation."""
    errors: list[str] = []
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return {}, [f"Cannot read split manifest {manifest_path}: {exc}"]
    if not isinstance(manifest, dict):
        return {}, ["Split manifest must be a JSON object"]

    owners: dict[str, str] = {}
    sizes: dict[str, int] = {}
    for split in SPLITS:
        cases = manifest.get(split)
        if not isinstance(cases, list):
            errors.append(f"{split}: expected a list of case IDs")
            continue
        sizes[split] = len(cases)
        seen: set[str] = set()
        for position, case in enumerate(cases, start=1):
            if not isinstance(case, str) or not CASE_ID.fullmatch(case):
                errors.append(f"{split}[{position}]: invalid case ID {case!r}")
                continue
            if case in seen:
                errors.append(f"{case}: duplicate within {split}")
            seen.add(case)
            previous = owners.get(case)
            if previous is not None and previous != split:
                errors.append(f"{case}: leakage between {previous} and {split}")
            else:
                owners[case] = split

    try:
        rows = [match.group(1) for line in mapping_path.read_text(encoding="utf-8").splitlines()
                if (match := CASE_ROW.match(line))]
    except (OSError, UnicodeError) as exc:
        errors.append(f"Cannot read case table {mapping_path}: {exc}")
        return sizes, errors
    if not rows:
        errors.append(f"No case IDs found in {mapping_path}")
        return sizes, errors
    for case, count in sorted(Counter(rows).items()):
        if count > 1:
            errors.append(f"{case}: duplicate in case table ({count} rows)")
    source_cases = set(rows)
    for case in sorted(source_cases - owners.keys()):
        errors.append(f"{case}: missing from all splits")
    for case in sorted(owners.keys() - source_cases):
        errors.append(f"{case}: not found in case table")
    return sizes, errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST,
                        help="JSON file with train, validation and test case lists")
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING,
                        help="Markdown table of all source cases")
    args = parser.parse_args()
    sizes, errors = check_split(args.manifest, args.mapping)
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        print(f"Split check failed: {len(errors)} error(s).", file=sys.stderr)
        return 1
    counts = ", ".join(f"{split}={sizes[split]}" for split in SPLITS)
    print(f"Split check passed: {counts}; {sum(sizes.values())} unique cases, no leakage.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
