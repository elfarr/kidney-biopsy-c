"""Download and check one public MONKEY sample without the training stack."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5, sha256
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
import json
from math import ceil
from pathlib import Path
import shutil
from zipfile import ZipFile

import requests
from PIL import Image, ImageDraw
import yaml

from load_case import image_size, inside_roi, load_image_region, load_pixel_points


PROJECT_ROOT = Path(__file__).resolve().parents[1]
S3_BASE = "https://monkey-training.s3.amazonaws.com/"
OFFICIAL_COMMIT = "39ac881a2877e5f3ecab99b1ae6993bbe38f837b"
DOT2POLYGON_SHA256 = "9ab38e1c13f0db4d5f1d2b99928cc0a5c2b624636138a46bd12c1452b7589335"
CHUNK_SIZE = 4 * 1024 * 1024


def get(url: str, *, headers: dict[str, str] | None = None) -> requests.Response:
    for attempt in range(6):
        try:
            response = requests.get(url, headers=headers, timeout=(15, 120))
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == 5:
                raise
    raise AssertionError("unreachable")


def head(url: str) -> requests.Response:
    for attempt in range(6):
        try:
            response = requests.head(url, timeout=30)
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == 5:
                raise
    raise AssertionError("unreachable")


def download_small(key: str, target: Path) -> None:
    if target.is_file():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    response = get(S3_BASE + key)
    target.write_bytes(response.content)
    print(f"downloaded {key}: {target.stat().st_size} bytes", flush=True)


def download_slide(key: str, target: Path, workers: int) -> None:
    url = S3_BASE + key
    response = head(url)
    expected = int(response.headers["Content-Length"])
    etag = response.headers.get("ETag", "").strip('"')
    if target.is_file() and target.stat().st_size == expected:
        verify_etag(target, etag)
        print(f"slide already complete: {expected} bytes", flush=True)
        return

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    if target.exists():
        raise ValueError(f"Incomplete file has final name: {target}")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > expected:
        raise ValueError(f"Partial file exceeds remote size: {partial}")

    parts_dir = target.parent / (target.name + ".parts")
    parts_dir.mkdir(exist_ok=True)
    intervals = [(start, min(start + CHUNK_SIZE, expected) - 1) for start in range(offset, expected, CHUNK_SIZE)]

    def fetch_part(interval: tuple[int, int]) -> Path:
        start, end = interval
        part = parts_dir / f"{start:012d}.part"
        required = end - start + 1
        if part.is_file() and part.stat().st_size == required:
            return part
        response = get(url, headers={"Range": f"bytes={start}-{end}"})
        if response.status_code != 206 or len(response.content) != required:
            raise ValueError(f"Invalid Range response for {start}-{end}")
        temp = part.with_suffix(".tmp")
        temp.write_bytes(response.content)
        temp.replace(part)
        return part

    print(f"downloading {key}: {offset}/{expected} bytes, {len(intervals)} parts", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, part in enumerate(pool.map(fetch_part, intervals), 1):
            with partial.open("ab") as output, part.open("rb") as source:
                shutil.copyfileobj(source, output)
            part.unlink()
            if index % 5 == 0 or index == len(intervals):
                print(f"slide: {partial.stat().st_size}/{expected} bytes", flush=True)

    if partial.stat().st_size != expected:
        raise ValueError(f"Incomplete slide: {partial.stat().st_size}/{expected}")
    partial.replace(target)
    parts_dir.rmdir()
    verify_etag(target, etag)
    print(f"slide complete: {target}", flush=True)


def verify_etag(path: Path, etag: str) -> None:
    if not etag:
        return
    digest, separator, count_text = etag.partition("-")
    if separator:
        count = int(count_text)
        part_size = 8 * 1024 * 1024
        if ceil(path.stat().st_size / part_size) != count:
            print("S3 ETag uses a different multipart size; size and TIFF readability will be checked", flush=True)
            return
        digests = []
        with path.open("rb") as source:
            while part := source.read(part_size):
                digests.append(md5(part).digest())
        actual = md5(b"".join(digests)).hexdigest()
        if actual != digest:
            raise ValueError(f"S3 multipart ETag mismatch: {actual} != {digest}")
    else:
        checksum = md5()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                checksum.update(block)
        if checksum.hexdigest() != digest:
            raise ValueError("S3 ETag mismatch")
    print("S3 ETag verified", flush=True)


def official_converter(cache_dir: Path):
    source = cache_dir / "dot2polygon.py"
    if not source.is_file():
        url = f"https://codeload.github.com/computationalpathologygroup/monkey-challenge/zip/{OFFICIAL_COMMIT}"
        archive = ZipFile(BytesIO(get(url).content))
        member = next(name for name in archive.namelist() if name.endswith("/algorithm-tutorial/utils/dot2polygon.py"))
        content = archive.read(member)
        if sha256(content).hexdigest() != DOT2POLYGON_SHA256:
            raise ValueError("Official dot2polygon.py hash mismatch")
        cache_dir.mkdir(parents=True, exist_ok=True)
        source.write_bytes(content)
    if sha256(source.read_bytes()).hexdigest() != DOT2POLYGON_SHA256:
        raise ValueError("Cached dot2polygon.py hash mismatch")
    spec = spec_from_file_location("monkey_official_dot2polygon", source)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load official dot2polygon.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.dot2polygon


def slide_patch(slide: Path, points: dict[str, list[tuple[float, float]]], output: Path,
                rois: dict[str, list]) -> dict:
    width, height = image_size(slide)
    counts = {name: len(values) for name, values in points.items()}
    in_bounds = {
        name: sum(0 <= x < width and 0 <= y < height for x, y in values)
        for name, values in points.items()
    }
    if counts != in_bounds:
        raise ValueError(f"Annotation coordinates outside slide: {counts}, {in_bounds}")

    roi_points = {}
    for name, values in points.items():
        if not rois[name]:
            raise ValueError(f"No annotated ROI for {name}")
        masks = [inside_roi(values, roi["polygon"]) for roi in rois[name]]
        roi_points[name] = [point for point, flags in zip(values, zip(*masks)) if any(flags)]
    in_roi = {name: len(values) for name, values in roi_points.items()}
    bins = Counter((int(x) // 512, int(y) // 512) for values in roi_points.values() for x, y in values)
    if not bins:
        raise ValueError("No annotated points")
    bx, by = bins.most_common(1)[0][0]
    x0, y0 = bx * 512, by * 512
    x1, y1 = min(x0 + 512, width), min(y0 + 512, height)
    crop = load_image_region(slide, x0, y0, x1 - x0, y1 - y0)

    overlay = crop.copy()
    draw = ImageDraw.Draw(overlay)
    visible = {}
    for name, color in (("lymphocytes", "#00ffff"), ("monocytes", "#ff3333")):
        selected = [(x - x0, y - y0) for x, y in roi_points[name] if x0 <= x < x1 and y0 <= y < y1]
        visible[name] = len(selected)
        for x, y in selected:
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), outline=color, width=2)
    comparison = Image.new("RGB", (2 * crop.width, crop.height))
    comparison.paste(crop, (0, 0))
    comparison.paste(overlay, (crop.width, 0))
    output.parent.mkdir(parents=True, exist_ok=True)
    comparison.save(output)
    return {"dimensions": [width, height], "counts": counts, "in_bounds": in_bounds,
            "in_roi": in_roi, "crop": [x0, y0, x1, y1], "visible": visible}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-id", default="D_P000019")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "sample")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    sample_id = args.sample_id
    if not sample_id.replace("_", "").isalnum():
        parser.error("Invalid sample id")
    data_dir = args.data_dir.resolve()
    xml = data_dir / "annotations" / f"{sample_id}.xml"
    polygon = data_dir / "annotations_polygon" / f"{sample_id}_polygon.xml"
    slide = data_dir / "images" / f"{sample_id}_PAS_CPG.tif"

    download_small(f"annotations/xml/{sample_id}.xml", xml)
    for name in ("lymphocytes", "monocytes"):
        download_small(
            f"annotations/json_pixel/{sample_id}_{name}.json",
            data_dir / "annotations" / f"{sample_id}_{name}.json",
        )
    polygon.parent.mkdir(parents=True, exist_ok=True)
    official_converter(data_dir / "_official")(
        str(xml), 4.5, 11.0, 0.25, str(polygon)
    )
    print(f"official dot2polygon: {polygon}", flush=True)

    download_slide(f"images/pas-cpg/{sample_id}_PAS_CPG.tif", slide, args.workers)
    config = {"training": [{"wsa": {"path": str(polygon)}, "wsi": {"path": str(slide)}}]}
    config_path = data_dir / "training.yml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(f"training config: {config_path}", flush=True)

    dimensions = image_size(slide)
    points, rois = {}, {}
    for name in ("lymphocytes", "monocytes"):
        annotation = data_dir / "annotations" / f"{sample_id}_{name}.json"
        points[name] = load_pixel_points(annotation, expected_class=name, dimensions=dimensions)
        rois[name] = json.loads(annotation.read_bytes())["rois"]
    result_dir = PROJECT_ROOT / "results" / "monkey_sample"
    preview = result_dir / f"{sample_id}_comparison.png"
    result = slide_patch(slide, points, preview, rois)
    result.update({"sample_id": sample_id, "slide": str(slide), "config": str(config_path), "preview": str(preview)})
    summary = result_dir / f"{sample_id}_summary.json"
    summary.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"verified {sum(result['counts'].values())} points; preview: {preview}", flush=True)


if __name__ == "__main__":
    main()
