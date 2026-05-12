import argparse
import hashlib
import json
import re
import ssl
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Iterable, List, Tuple

from PIL import Image, ImageDraw


SPLIT_MAP = {
    "train": "MainCar-TR",
    "val": "MainCar-VAL",
    "test": "MainCar-TE",
}

VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def sanitize_filename(name: str) -> str:
    name = name.strip().replace("\\", "_").replace("/", "_")
    name = re.sub(r"[\s]+", "_", name)
    name = re.sub(r"[^0-9A-Za-z._-]", "_", name)
    name = re.sub(r"_+", "_", name).strip("._")
    return name or "image"


def get_extension(file_name: str, url: str) -> str:
    for candidate in (Path(file_name).suffix.lower(), Path(urllib.parse.urlparse(url).path).suffix.lower()):
        if candidate in VALID_EXTS:
            return candidate
    return ".jpg"


def build_output_stem(record: dict, index: int) -> str:
    file_name = str(record.get("file") or "").strip()
    url = str(record.get("url") or "").strip()
    if file_name:
        stem = sanitize_filename(Path(file_name).stem)
    elif url:
        stem = sanitize_filename(Path(urllib.parse.urlparse(url).path).stem)
    else:
        stem = f"image_{index:06d}"
    digest = hashlib.sha1((file_name + "|" + url).encode("utf-8")).hexdigest()[:8]
    return f"{stem}_{digest}"


def decode_segments(segments: Iterable[list], width: int, height: int) -> List[List[Tuple[float, float]]]:
    polygons: List[List[Tuple[float, float]]] = []
    for segment in segments:
        if not isinstance(segment, list) or len(segment) < 7:
            continue
        coords = segment[1:] if len(segment) % 2 == 1 else segment
        polygon: List[Tuple[float, float]] = []
        for i in range(0, len(coords) - 1, 2):
            x = float(coords[i]) * width
            y = float(coords[i + 1]) * height
            polygon.append((x, y))
        if len(polygon) >= 3:
            polygons.append(polygon)
    return polygons


def draw_mask(width: int, height: int, polygons: List[List[Tuple[float, float]]]) -> Image.Image:
    mask = Image.new("L", (width, height), 0)
    drawer = ImageDraw.Draw(mask)
    for polygon in polygons:
        drawer.polygon(polygon, fill=255)
    return mask


def ensure_dirs(root: Path) -> None:
    for split_dir in SPLIT_MAP.values():
        (root / split_dir / "im").mkdir(parents=True, exist_ok=True)
        (root / split_dir / "gt").mkdir(parents=True, exist_ok=True)


def download_file(url: str, save_path: Path, timeout: int) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    context = ssl.create_default_context()
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout, context=context) as response:
        data = response.read()
    save_path.write_bytes(data)


def convert_dataset(ndjson_path: Path, output_root: Path, timeout: int, skip_existing: bool) -> None:
    ensure_dirs(output_root)

    with ndjson_path.open("r", encoding="utf-8") as f:
        header = json.loads(next(f))
        print(f"dataset_name={header.get('name')}")
        print(f"class_names={header.get('class_names')}")

        converted = 0
        for index, line in enumerate(f, start=1):
            record = json.loads(line)
            if record.get("type") != "image":
                continue

            split = str(record.get("split") or "").strip().lower()
            if split not in SPLIT_MAP:
                print(f"skip record {index}: unknown split {split!r}")
                continue

            width = int(record["width"])
            height = int(record["height"])
            url = str(record.get("url") or "").strip()
            annotations = record.get("annotations") or {}
            segments = annotations.get("segments") if isinstance(annotations, dict) else None
            if not segments:
                print(f"skip record {index}: no segments")
                continue

            polygons = decode_segments(segments, width, height)
            if not polygons:
                print(f"skip record {index}: invalid polygons")
                continue

            stem = build_output_stem(record, index)
            ext = get_extension(str(record.get("file") or ""), url)
            image_path = output_root / SPLIT_MAP[split] / "im" / f"{stem}{ext}"
            mask_path = output_root / SPLIT_MAP[split] / "gt" / f"{stem}.png"

            if not (skip_existing and image_path.exists()):
                if not url:
                    print(f"skip record {index}: missing image url")
                    continue
                download_file(url, image_path, timeout=timeout)

            if not (skip_existing and mask_path.exists()):
                mask = draw_mask(width, height, polygons)
                mask.save(mask_path)

            converted += 1
            if converted % 20 == 0:
                print(f"converted={converted}")

    print(f"done, converted={converted}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Ultralytics NDJSON segmentation export to BiRefNet dataset.")
    parser.add_argument(
        "--ndjson",
        default="mytrain/datasets/car-complete-seg-birefnet.ndjson",
        help="Path to Ultralytics NDJSON file",
    )
    parser.add_argument(
        "--output-root",
        default="mytrain/datasets/MainCar",
        help="Output root directory that will contain MainCar-TR/VAL/TE",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="HTTP timeout seconds for image download",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip downloading and writing files that already exist",
    )
    args = parser.parse_args()

    convert_dataset(
        ndjson_path=Path(args.ndjson),
        output_root=Path(args.output_root),
        timeout=args.timeout,
        skip_existing=args.skip_existing,
    )


if __name__ == "__main__":
    main()
