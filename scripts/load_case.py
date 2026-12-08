"""Read a MONKEY PAS CPG image region and pixel-coordinate cell annotations.

The whole-slide TIFF is never decoded into memory. Coordinates use level-0
image pixels; JSON files from ``annotations/json_mm`` are not accepted here.
"""

from __future__ import annotations

import json
from math import ceil, isfinite
from pathlib import Path

import numpy as np
from PIL import Image
import tifffile


Point = tuple[float, float]
CLASSES = ("lymphocytes", "monocytes")


def inside_roi(points, polygon) -> np.ndarray:
    """Return membership in a level-0 pixel polygon, including its boundary."""
    vertices = np.asarray(polygon, dtype=float)
    if (vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) < 3
            or not np.isfinite(vertices).all()):
        raise ValueError("Expected a finite ROI polygon with at least three vertices")
    x, y = np.asarray(points, dtype=float).reshape(-1, 2).T
    inside = np.zeros(len(x), dtype=bool)
    boundary = np.zeros_like(inside)
    ax, ay = vertices[-1]
    for bx, by in vertices:
        dx, dy = bx - ax, by - ay
        cross = (x - ax) * dy - (y - ay) * dx
        boundary |= ((cross == 0) & (x >= min(ax, bx)) & (x <= max(ax, bx))
                     & (y >= min(ay, by)) & (y <= max(ay, by)))
        if dy != 0:
            inside ^= ((ay > y) != (by > y)) & ((cross < 0) if dy > 0 else (cross > 0))
        ax, ay = bx, by
    return inside | boundary


def image_size(tiff_path: Path) -> tuple[int, int]:
    """Return (width, height) of the level-0 TIFF image without loading pixels."""
    with tifffile.TiffFile(tiff_path) as tif:
        page = tif.pages[0]
        return page.imagewidth, page.imagelength


def load_image_region(tiff_path: Path, x: int, y: int, width: int, height: int) -> Image.Image:
    """Read one rectangular region from a tiled level-0 PAS TIFF as RGB."""
    if any(not isinstance(value, int) or isinstance(value, bool) for value in (x, y, width, height)):
        raise TypeError("x, y, width, and height must be integers")
    if x < 0 or y < 0 or width <= 0 or height <= 0:
        raise ValueError("Region must have nonnegative origin and positive size")

    with tifffile.TiffFile(tiff_path) as tif, Path(tiff_path).open("rb") as source:
        page = tif.pages[0]
        image_width, image_height = page.imagewidth, page.imagelength
        if x + width > image_width or y + height > image_height:
            raise ValueError(f"Region exceeds image size {image_width}x{image_height}")
        if not page.is_tiled:
            raise ValueError("Expected a tiled PAS CPG TIFF")

        region = Image.new("RGB", (width, height))
        tiles_per_row = ceil(image_width / page.tilewidth)
        for tile_y in range(y // page.tilelength, ceil((y + height) / page.tilelength)):
            for tile_x in range(x // page.tilewidth, ceil((x + width) / page.tilewidth)):
                index = tile_y * tiles_per_row + tile_x
                source.seek(page.dataoffsets[index])
                byte_count = page.databytecounts[index]
                encoded = source.read(byte_count)
                if len(encoded) != byte_count:
                    raise ValueError(f"Incomplete TIFF tile {index}")
                decoded, _, _ = page.decode(encoded, index, jpegtables=page.jpegtables)
                if decoded is None:
                    raise ValueError(f"Cannot decode TIFF tile {index}")
                tile = Image.fromarray(decoded[0]).convert("RGB")
                region.paste(tile, (tile_x * page.tilewidth - x, tile_y * page.tilelength - y))
        return region


def load_pixel_points(
    json_path: Path,
    *,
    expected_class: str | None = None,
    dimensions: tuple[int, int] | None = None,
) -> list[Point]:
    """Read (x, y) points from MONKEY ``json_pixel`` or ``data/sample`` JSON."""
    path = Path(json_path)
    if path.parent.name == "json_mm":
        raise ValueError(f"Millimetre coordinates are not pixel coordinates: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("type") != "Multiple points":
        raise ValueError(f"Expected a MONKEY 'Multiple points' JSON: {path}")
    if expected_class is not None and data.get("name") != expected_class:
        raise ValueError(f"Expected class {expected_class!r} in {path}")
    if not isinstance(data.get("points"), list):
        raise ValueError(f"Missing points list: {path}")

    points: list[Point] = []
    for index, item in enumerate(data["points"]):
        pair = item.get("point") if isinstance(item, dict) else None
        if not isinstance(pair, list) or len(pair) < 2:
            raise ValueError(f"Invalid point {index} in {path}")
        x, y = pair[:2]
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) for value in (x, y)):
            raise ValueError(f"Non-numeric point {index} in {path}")
        if dimensions is not None and not (0 <= x < dimensions[0] and 0 <= y < dimensions[1]):
            raise ValueError(f"Point {index} outside image in {path}: ({x}, {y})")
        points.append((float(x), float(y)))
    return points


def load_case_patch(
    data_dir: Path,
    case_id: str,
    x: int,
    y: int,
    width: int,
    height: int,
) -> tuple[Image.Image, dict[str, list[Point]]]:
    """Load a ``data/sample`` patch and labels relative to its top-left corner."""
    data_dir = Path(data_dir)
    tiff_path = data_dir / "images" / f"{case_id}_PAS_CPG.tif"
    image = load_image_region(tiff_path, x, y, width, height)
    dimensions = image_size(tiff_path)
    labels: dict[str, list[Point]] = {}
    for cell_type in CLASSES:
        annotation = data_dir / "annotations" / f"{case_id}_{cell_type}.json"
        global_points = load_pixel_points(annotation, expected_class=cell_type, dimensions=dimensions)
        labels[cell_type] = [(px - x, py - y) for px, py in global_points if x <= px < x + width and y <= py < y + height]
    return image, labels
