"""Count MONKEY cell annotations by case, class, split, and center."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from statistics import median, quantiles
import time

import requests

from check_split import check_split


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs" / "splits" / "monkey_public_v1.json"
MAPPING = ROOT / "docs" / "scan_mapping.md"
CACHE = ROOT / "results" / "class_statistics" / "json_pixel"
SUMMARY = ROOT / "results" / "class_statistics" / "summary.json"
REPORT = ROOT / "docs" / "class_statistics.md"
S3_BASE = "https://monkey-training.s3.amazonaws.com/annotations/json_pixel/"
CLASSES = ("lymphocytes", "monocytes", "inflammatory-cells")
SPLITS = ("train", "validation", "test")


def read_annotation(content: bytes, case_id: str, cell_type: str) -> int:
    try:
        data = json.loads(content)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON for {case_id} {cell_type}: {exc}") from exc
    if (not isinstance(data, dict) or data.get("name") != cell_type
            or data.get("type") != "Multiple points" or not isinstance(data.get("points"), list)):
        raise ValueError(f"Unexpected annotation schema for {case_id} {cell_type}")
    return len(data["points"])


def count_file(case_id: str, cell_type: str, cache_dir: Path, offline: bool, refresh: bool) -> tuple[int, str]:
    filename = f"{case_id}_{cell_type}.json"
    path = cache_dir / filename
    if path.is_file() and not refresh:
        content = path.read_bytes()
    else:
        if offline:
            raise FileNotFoundError(f"Missing cached annotation: {path}")
        url = S3_BASE + filename
        for attempt in range(3):
            try:
                response = requests.get(url, timeout=(15, 60))
                response.raise_for_status()
                content = response.content
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(1 << attempt)
        cache_dir.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(content)
        temporary.replace(path)
    return read_annotation(content, case_id, cell_type), sha256(content).hexdigest()


def summarize(values: list[int]) -> dict[str, float | int]:
    q1, _, q3 = quantiles(values, n=4, method="inclusive")
    return {"min": min(values), "q1": q1, "median": median(values),
            "q3": q3, "max": max(values)}


def totals(rows: list[dict]) -> dict[str, int]:
    return {name: sum(row[name] for row in rows) for name in CLASSES}


def pct(numerator: int, denominator: int) -> str:
    return f"{100 * numerator / denominator:.1f}".replace(".", ",") if denominator else "—"


def format_number(value: float | int) -> str:
    return f"{value:g}".replace(".", ",")


def make_report(rows: list[dict], summary: dict) -> str:
    counts = totals(rows)
    total_primary = counts["lymphocytes"] + counts["monocytes"]
    ratio = f"{counts['lymphocytes'] / counts['monocytes']:.2f}".replace(".", ",")
    balance = summary["balance"]
    lines = [
        "# Число клеточных меток в публичной части MONKEY",
        "",
        f"Отчёт сформирован {summary['generated_at_utc'][:10]} по публичным "
        "[`annotations/json_pixel/`](https://monkey-training.s3.amazonaws.com/?list-type=2&prefix=annotations%2Fjson_pixel%2F&max-keys=1000) "
        f"и закреплённому [разделению случаев](../configs/splits/monkey_public_v1.json). "
        f"Включено случаев: {len(rows)} из [таблицы сканов](scan_mapping.md). "
        "Подсчёт включает все записи `points` в JSON, в том числе метки за границами полигонов ROI. "
        "Локальные TIFF для подсчёта не нужны; скачанные JSON хранятся в игнорируемом Git каталоге `results/class_statistics/json_pixel/`.",
        "",
        "## Баланс классов",
        "",
        "| Лимфоциты | Моноциты | Лимфоциты от двух основных классов | Отношение лимфоциты/моноциты |",
        "| ---: | ---: | ---: | ---: |",
        f"| {counts['lymphocytes']} | {counts['monocytes']} | {pct(counts['lymphocytes'], total_primary)}% "
        f"| {ratio}:1 |",
        "",
        f"По случаям: лимфоцитов больше в {balance['lymphocytes_more']}, "
        f"моноцитов — в {balance['monocytes_more']}, поровну — в {balance['equal']} случаях. "
        f"В {balance['at_least_twofold']} случаях один из классов превосходит другой как минимум вдвое. "
        f"Пустых аннотаций лимфоцитов: {balance['zero_lymphocytes']}; моноцитов: {balance['zero_monocytes']}.",
        "",
        f"Объединённых меток `inflammatory-cells` найдено {counts['inflammatory-cells']}. "
        "Это производная категория, поэтому она не включена в знаменатель долей двух классов. "
        f"Расхождений между её числом и суммой двух классов: {len(summary['combined_mismatches'])} случаев.",
        "",
        "## Распределение меток на случай",
        "",
        "Квартили рассчитаны методом `statistics.quantiles(..., method='inclusive')` по 81 случаю.",
        "",
        "| Метки | Минимум | Q1 | Медиана | Q3 | Максимум |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in (("lymphocytes", "Лимфоциты"), ("monocytes", "Моноциты"),
                       ("total_primary", "Два класса вместе")):
        stats = summary["distribution"][key]
        lines.append(f"| {label} | " + " | ".join(format_number(stats[k]) for k in
                     ("min", "q1", "median", "q3", "max")) + " |")

    lines += [
        "",
        "## По внутренним выборкам",
        "",
        "Validation и test здесь означают части открытого тренировочного набора, а не официальные выборки челленджа. "
        "Разделение стратифицировалось по центру, но не по числу клеток или соотношению классов.",
        "",
        "| Выборка | Случаев | Лимфоциты | Моноциты | Доля лимфоцитов | Медиана всех меток на случай |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split in SPLITS:
        group = [row for row in rows if row["split"] == split]
        group_counts = totals(group)
        lines.append(f"| {split} | {len(group)} | {group_counts['lymphocytes']} | "
                     f"{group_counts['monocytes']} | "
                     f"{pct(group_counts['lymphocytes'], group_counts['lymphocytes'] + group_counts['monocytes'])}% | "
                     f"{format_number(median(row['total_primary'] for row in group))} |")
    train = [row for row in rows if row["split"] == "train"]
    test = [row for row in rows if row["split"] == "test"]
    train_counts, test_counts = totals(train), totals(test)
    lines.append("")
    lines.append(
        "В этом разделении test содержит более высокую долю лимфоцитов "
        f"({pct(test_counts['lymphocytes'], test_counts['lymphocytes'] + test_counts['monocytes'])}% "
        "против "
        f"{pct(train_counts['lymphocytes'], train_counts['lymphocytes'] + train_counts['monocytes'])}% "
        "в train) и больше меток на типичный случай "
        f"(медиана {format_number(median(row['total_primary'] for row in test))} против "
        f"{format_number(median(row['total_primary'] for row in train))}). "
        "Это описательная разница; выборки не балансировались по меткам."
    )
    lines += [
        "",
        "## По центрам",
        "",
        "| Центр | Случаев | Лимфоциты | Моноциты | Доля лимфоцитов |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for center in "ABCD":
        group = [row for row in rows if row["center"] == center]
        group_counts = totals(group)
        lines.append(f"| {center} | {len(group)} | {group_counts['lymphocytes']} | "
                     f"{group_counts['monocytes']} | "
                     f"{pct(group_counts['lymphocytes'], group_counts['lymphocytes'] + group_counts['monocytes'])}% |")
    lines += [
        "",
        "## Таблица по случаям",
        "",
        "Доля лимфоцитов вычислена только среди лимфоцитов и моноцитов. "
        "Для воспроизведения из кэша: `.\\.venv\\Scripts\\python.exe scripts/class_statistics.py --offline`; "
        "для повторной проверки S3: `--refresh`. Скрипт сохраняет также `results/class_statistics/summary.json` "
        "с хешами исходных файлов.",
        "",
        "| Случай | Выборка | Лимфоциты | Моноциты | Всего | Доля лимфоцитов |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(f"| `{row['case_id']}` | {row['split']} | {row['lymphocytes']} | "
                     f"{row['monocytes']} | {row['total_primary']} | "
                     f"{pct(row['lymphocytes'], row['total_primary'])}% |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=REPORT)
    parser.add_argument("--summary-json", type=Path, default=SUMMARY)
    parser.add_argument("--offline", action="store_true", help="Use only cached JSON files")
    parser.add_argument("--refresh", action="store_true", help="Fetch all JSON files again")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.offline and args.refresh:
        parser.error("--offline and --refresh are mutually exclusive")
    if args.workers < 1:
        parser.error("--workers must be positive")

    _, errors = check_split(MANIFEST, MAPPING)
    if errors:
        raise ValueError("Invalid case split: " + "; ".join(errors))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    owner = {case_id: split for split in SPLITS for case_id in manifest[split]}
    case_ids = sorted(owner)
    counts: dict[tuple[str, str], int] = {}
    hashes: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(count_file, case_id, cell_type, args.cache_dir,
                            args.offline, args.refresh): (case_id, cell_type)
                for case_id in case_ids for cell_type in CLASSES}
        for index, future in enumerate(as_completed(jobs), start=1):
            case_id, cell_type = jobs[future]
            count, digest = future.result()
            counts[(case_id, cell_type)] = count
            hashes[f"{case_id}_{cell_type}.json"] = digest
            if index % 30 == 0 or index == len(jobs):
                print(f"Validated {index}/{len(jobs)} annotation files", flush=True)

    rows = []
    for case_id in case_ids:
        lymphocytes = counts[(case_id, "lymphocytes")]
        monocytes = counts[(case_id, "monocytes")]
        rows.append({"case_id": case_id, "center": case_id[0], "split": owner[case_id],
                     "lymphocytes": lymphocytes, "monocytes": monocytes,
                     "inflammatory-cells": counts[(case_id, "inflammatory-cells")],
                     "total_primary": lymphocytes + monocytes})
    mismatches = [row["case_id"] for row in rows
                  if row["inflammatory-cells"] != row["total_primary"]]
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": S3_BASE,
        "split_file": str(MANIFEST.relative_to(ROOT)).replace("\\", "/"),
        "cases": len(rows),
        "files": len(hashes),
        "totals": totals(rows),
        "balance": {
            "lymphocytes_more": sum(row["lymphocytes"] > row["monocytes"] for row in rows),
            "monocytes_more": sum(row["monocytes"] > row["lymphocytes"] for row in rows),
            "equal": sum(row["lymphocytes"] == row["monocytes"] for row in rows),
            "at_least_twofold": sum(max(row["lymphocytes"], row["monocytes"]) >=
                                    2 * min(row["lymphocytes"], row["monocytes"]) for row in rows),
            "zero_lymphocytes": sum(row["lymphocytes"] == 0 for row in rows),
            "zero_monocytes": sum(row["monocytes"] == 0 for row in rows),
        },
        "distribution": {name: summarize([row[name] for row in rows]) for name in
                         ("lymphocytes", "monocytes", "total_primary")},
        "combined_mismatches": mismatches,
        "rows": rows,
        "file_sha256": dict(sorted(hashes.items())),
    }
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(make_report(rows, summary), encoding="utf-8")
    print(f"Cases: {len(rows)}; lymphocytes: {summary['totals']['lymphocytes']}; "
          f"monocytes: {summary['totals']['monocytes']}; combined mismatches: {len(mismatches)}")
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
