"""Check local MONKEY files, formats, annotation coordinates, and case counts.

Examples:
    python scripts/check_dataset.py
    python scripts/check_dataset.py --layout raw --expected-cases 80
"""

from __future__ import annotations

import argparse
import json
from math import isfinite
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import tifffile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_CLASSES = ("lymphocytes", "monocytes")
ALL_CLASSES = (*REQUIRED_CLASSES, "inflammatory-cells")


def collect_files(directory: Path, endings: tuple[str, ...], issues: list[str]) -> dict[str, Path]:
    """Index files by case ID and report unexpected names or duplicates."""
    found: dict[str, Path] = {}
    if not directory.is_dir():
        issues.append(f"Нет каталога: {directory}")
        return found
    extensions = {ending[ending.rfind("."):].lower() for ending in endings}
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        if path.suffix.lower() not in extensions and not path.name.endswith(".partial"):
            continue
        ending = next((item for item in endings if path.name.endswith(item)), None)
        if ending is None:
            issues.append(f"Неожиданное имя файла: {path}")
            continue
        case_id = path.name[: -len(ending)]
        if not case_id or not all(char.isalnum() or char == "_" for char in case_id):
            issues.append(f"Некорректный ID случая: {path}")
        elif case_id in found:
            issues.append(f"Два файла для случая {case_id}: {found[case_id]} и {path}")
        else:
            found[case_id] = path
    return found


def check_tiff(path: Path, issues: list[str]) -> tuple[int, int] | None:
    if path.stat().st_size == 0:
        issues.append(f"Пустой TIFF: {path}")
        return None
    try:
        with tifffile.TiffFile(path) as image:
            page = image.pages[0]
            width, height = page.imagewidth, page.imagelength
            if width <= 0 or height <= 0:
                raise ValueError("нулевые размеры")
            return width, height
    except (OSError, ValueError, IndexError, KeyError, tifffile.TiffFileError) as exc:
        issues.append(f"Не читается TIFF {path}: {exc}")
        return None


def check_xml(path: Path, issues: list[str]) -> None:
    try:
        root = ET.parse(path).getroot()
        if root.tag != "ASAP_Annotations" or root.find("Annotations") is None:
            raise ValueError("ожидался корень ASAP_Annotations с Annotations")
    except (ET.ParseError, OSError, ValueError) as exc:
        issues.append(f"Некорректный XML {path}: {exc}")


def check_json(
    path: Path,
    cell_type: str,
    dimensions: tuple[int, int] | None,
    issues: list[str],
) -> int | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("type") != "Multiple points":
            raise ValueError("ожидался объект типа 'Multiple points'")
        if data.get("name") != cell_type:
            raise ValueError(f"ожидался класс '{cell_type}', получен {data.get('name')!r}")
        points = data.get("points")
        if not isinstance(points, list):
            raise ValueError("поле points должно быть списком")
        rois = data.get("rois")
        if not isinstance(rois, list) or not rois:
            raise ValueError("нет непустого списка rois")
        area = data.get("area_rois")
        if isinstance(area, bool) or not isinstance(area, (int, float)) or not isfinite(area) or area <= 0:
            raise ValueError("area_rois должна быть положительным числом")
        for index, item in enumerate(points):
            point = item.get("point") if isinstance(item, dict) else None
            if not isinstance(point, list) or len(point) < 2:
                raise ValueError(f"points[{index}].point должен содержать x и y")
            x, y = point[:2]
            if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) for value in (x, y)):
                raise ValueError(f"points[{index}] содержит нечисловые координаты")
            if dimensions is not None and not (0 <= x < dimensions[0] and 0 <= y < dimensions[1]):
                raise ValueError(f"points[{index}] вне границ TIFF: ({x}, {y})")
        return len(points)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        issues.append(f"Некорректный JSON {path}: {exc}")
        return None


def inspect(root: Path, layout: str, expected_cases: int | None) -> tuple[int, int, list[str]]:
    issues: list[str] = []
    if not root.is_dir():
        return 0, 0, [f"Нет каталога данных: {root}"]

    if layout == "sample":
        image_dir = root / "images"
        json_dir = root / "annotations"
        xml_dir = json_dir
        mm_dir = None
    else:
        image_dir = root / "images" / "pas-cpg"
        json_dir = root / "annotations" / "json_pixel"
        xml_dir = root / "annotations" / "xml"
        mm_dir = root / "annotations" / "json_mm"

    if not json_dir.is_dir():
        issues.append(f"Нет каталога: {json_dir}")
    images = collect_files(image_dir, ("_PAS_CPG.tif",), issues)
    xmls = collect_files(xml_dir, (".xml",), issues)
    json_by_class = {
        cell_type: collect_files(json_dir, (f"_{cell_type}.json",), [])
        for cell_type in ALL_CLASSES
    }
    # Inspect all JSON names once, including optional combined-cell annotations.
    if json_dir.is_dir():
        known_endings = tuple(f"_{cell_type}.json" for cell_type in ALL_CLASSES)
        for path in sorted(json_dir.glob("*.json")):
            if not any(path.name.endswith(ending) for ending in known_endings):
                issues.append(f"Неожиданное имя JSON: {path}")

    cases = set(images) | set(xmls)
    for files in json_by_class.values():
        cases.update(files)
    if not cases:
        issues.append(f"Случаи не найдены в {root}")

    complete = 0
    for case_id in sorted(cases):
        image = images.get(case_id)
        xml = xmls.get(case_id)
        missing = []
        if image is None:
            missing.append("PAS CPG TIFF")
        if xml is None:
            missing.append("XML")
        missing.extend(f"{cell_type}.json" for cell_type in REQUIRED_CLASSES if case_id not in json_by_class[cell_type])
        if missing:
            issues.append(f"{case_id}: отсутствует {', '.join(missing)}")
        else:
            complete += 1

        dimensions = check_tiff(image, issues) if image else None
        if xml:
            check_xml(xml, issues)
        for cell_type, files in json_by_class.items():
            if case_id in files:
                check_json(files[case_id], cell_type, dimensions, issues)

    if mm_dir is not None and mm_dir.is_dir():
        for path in sorted(mm_dir.glob("*.json")):
            cell_type = next((name for name in ALL_CLASSES if path.name.endswith(f"_{name}.json")), None)
            if cell_type is None:
                issues.append(f"Неожиданное имя JSON: {path}")
            else:
                check_json(path, cell_type, None, issues)

    if expected_cases is not None and complete != expected_cases:
        issues.append(f"Ожидалось {expected_cases} полных случаев, найдено {complete}")
    return len(cases), complete, issues


def main() -> int:
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=("sample", "raw"), default="sample")
    parser.add_argument("--data-dir", type=Path, help="Каталог набора вместо стандартного data/sample или data/monkey/raw")
    parser.add_argument("--expected-cases", type=int, help="Ожидаемое число полных случаев")
    args = parser.parse_args()
    if args.expected_cases is not None and args.expected_cases < 1:
        parser.error("--expected-cases должен быть положительным")
    root = args.data_dir or PROJECT_ROOT / ("data/sample" if args.layout == "sample" else "data/monkey/raw")
    total, complete, issues = inspect(root.resolve(), args.layout, args.expected_cases)
    print(f"Каталог: {root.resolve()}")
    print(f"Случаев по именам файлов: {total}; полных комплектов: {complete}")
    if issues:
        for issue in issues:
            print(f"ОШИБКА: {issue}", file=sys.stderr)
        print(f"Проверка не пройдена: {len(issues)} проблем(ы)", file=sys.stderr)
        return 1
    print("Проверка пройдена: файлы присутствуют, TIFF/XML/JSON читаются, координаты JSON в пикселях внутри TIFF")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
