"""Prepare an annotated, subject-disjoint six- or fifteen-class HaGRID subset."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
from http.client import IncompleteRead
import io
import json
from pathlib import Path
import random
import shutil
import time
import urllib.error
import urllib.request
import zipfile

from PIL import Image, ImageOps

from deeplearning.config import CLASS_SETS, DATA_DIR, GESTURE_CLASSES, PROCESSED_DATA_DIR, RAW_DATA_DIR, SEED
from deeplearning.dataset import SPLITS, inspect_dataset, require_valid

REPOSITORY = "ntsrigaud/hagrid-subset"
REVISION = "a95c8e47b17dc2fc28f85294461114d8719bf0bb"
BASE_URL = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}"
ANNOTATIONS_URL = (
    "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/"
    "datasets/hagrid_v2/annotations_with_landmarks/annotations.zip"
)
LICENSE_URL = "https://raw.githubusercontent.com/hukenovs/hagrid/master/license/en_us.pdf"
CLASS_MAPPING = {"like": "thumbs_up", "dislike": "thumbs_down", "peace": "peace",
                 "ok": "ok", "stop": "open_palm", "fist": "fist"}
EXTENDED_MAPPING = {**CLASS_MAPPING, **{label: label for label in CLASS_SETS["fifteen"][6:]}}
SOURCE_DIR = DATA_DIR / "sources" / "hagrid"


def fetch(url: str, headers: dict | None = None) -> bytes:
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers=headers or {})
            with urllib.request.urlopen(request, timeout=120) as response:
                if headers and "Range" in headers and response.status != 206:
                    raise ValueError("The annotation server must support HTTP Range requests.")
                return response.read()
        except (urllib.error.URLError, TimeoutError, IncompleteRead, ConnectionError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)
    raise AssertionError("Unreachable")


class RemoteZip(io.RawIOBase):
    """Read only selected members of the large official annotation archive."""

    def __init__(self):
        with urllib.request.urlopen(urllib.request.Request(ANNOTATIONS_URL, method="HEAD"), timeout=60) as response:
            self.size = int(response.headers["Content-Length"])
            self.etag = response.headers["ETag"]
        self.position = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        return self.position

    def read(self, size=-1):
        if size < 0:
            size = self.size - self.position
        if size <= 0:
            return b""
        data = fetch(ANNOTATIONS_URL, {"Range": f"bytes={self.position}-{min(self.size - 1, self.position + size - 1)}",
                                       "If-Match": self.etag})
        self.position += len(data)
        return data


def load_source_index(source_dir: Path, class_mapping: dict = CLASS_MAPPING) -> tuple[list[dict], dict]:
    source_dir.mkdir(parents=True, exist_ok=True)
    csv_path = source_dir / "annotations.csv"
    if not csv_path.exists():
        csv_path.write_bytes(fetch(f"{BASE_URL}/annotations.csv"))
    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    wanted = {Path(row["image_path"]).stem for row in rows if row["label"] in class_mapping}
    annotations_path = source_dir / ("selected_annotations.json" if class_mapping == CLASS_MAPPING else "selected_annotations_15.json")
    if not annotations_path.exists():
        previous = source_dir / "selected_annotations.json"
        annotations = json.loads(previous.read_text()) if previous.exists() else {}
        with zipfile.ZipFile(RemoteZip()) as archive:
            for label in class_mapping:
                label_ids = {Path(row["image_path"]).stem for row in rows if row["label"] == label}
                if label_ids.issubset(annotations):
                    continue
                for split in SPLITS:
                    entries = json.loads(archive.read(f"annotations/{split}/{label}.json"))
                    for image_id in wanted.intersection(entries):
                        entry = entries[image_id]
                        annotations[image_id] = {"subject_id": entry["user_id"], "split": split,
                                                 "labels": entry["labels"], "bboxes": entry["bboxes"]}
                    print(f"Annotations: {label}/{split}", flush=True)
        annotations_path.write_text(json.dumps(annotations, indent=2) + "\n", encoding="utf-8")
    license_path = source_dir / "LICENSE.pdf"
    if not license_path.exists():
        license_path.write_bytes(fetch(LICENSE_URL))
    return rows, json.loads(annotations_path.read_text(encoding="utf-8"))


def select_images(rows: list[dict], annotations: dict, per_class: int, seed: int,
                   class_mapping: dict = CLASS_MAPPING) -> list[dict]:
    if per_class < 20:
        raise ValueError("Use at least 20 images per class.")
    counts = (int(per_class * 0.7), int(per_class * 0.15), 0)
    counts = (*counts[:2], per_class - sum(counts[:2]))
    candidates = defaultdict(list)
    subject_splits = {}
    for row in rows:
        source_label = row["label"]
        if source_label not in class_mapping:
            continue
        image_id = Path(row["image_path"]).stem
        annotation = annotations.get(image_id)
        if not annotation or source_label not in annotation["labels"]:
            continue
        subject = annotation["subject_id"]
        split = annotation["split"]  # Official subject split, not the mirror's random split.
        if subject_splits.setdefault(subject, split) != split:
            raise ValueError("Official annotation metadata assigns a subject to multiple splits.")
        expected_path = f"data/{row['split']}/{source_label}/{image_id}.jpg"
        if row["image_path"] != expected_path:
            raise ValueError(f"Unexpected source image path: {row['image_path']}")
        boxes = [box for label, box in zip(annotation["labels"], annotation["bboxes"]) if label == source_label]
        box = max(boxes, key=lambda b: b[2] * b[3])
        candidates[source_label, split].append({
            "image_id": image_id, "class": class_mapping[source_label], "source_class": source_label,
            "split": split, "subject_id": subject, "bbox_xywh": box,
            "url": f"{BASE_URL}/{row['image_path']}",
        })
    rng = random.Random(seed)
    selected = []
    for label in class_mapping:
        for split, count in zip(SPLITS, counts):
            available = sorted(candidates[label, split], key=lambda item: item["image_id"])
            if len(available) < count:
                raise ValueError(f"{label}/{split}: need {count} annotated images; only {len(available)} available.")
            selected.extend(rng.sample(available, count))
    return selected


def crop_hand(image: Image.Image, bbox: list[float], size: int = 256) -> Image.Image:
    """Square hand crop with 20% context on each side; no gesture classifier."""
    x, y, width, height = bbox
    if width <= 0 or height <= 0 or x < 0 or y < 0 or x + width > 1.001 or y + height > 1.001:
        raise ValueError(f"Invalid normalized hand bounding box: {bbox}")
    image_width, image_height = image.size
    side = min(min(image.size), max(width * image_width, height * image_height) * 1.4)
    left = max(0, min(image_width - side, (x + width / 2) * image_width - side / 2))
    top = max(0, min(image_height - side, (y + height / 2) * image_height - side / 2))
    return image.crop((round(left), round(top), round(left + side), round(top + side))).resize(
        (size, size), Image.Resampling.LANCZOS,
    )


def download_image(item: dict, cache: Path) -> dict:
    image_path = cache / f"{item['image_id']}.png"
    metadata_path = image_path.with_suffix(".json")
    if image_path.exists() and metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if all(metadata.get(key) == value for key, value in item.items()):
            with Image.open(image_path) as image:
                image.load()
                digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
            if digest == metadata.get("sha256_rgb"):
                return metadata
    content = fetch(item["url"])
    with Image.open(io.BytesIO(content)) as original:
        original.load()
        # HaGRID bounding boxes refer to the decoded image coordinate system.
        image = crop_hand(ImageOps.exif_transpose(original).convert("RGB"), item["bbox_xywh"])
    temporary_image = image_path.with_suffix(".part")
    image.save(temporary_image, format="PNG")
    temporary_image.replace(image_path)
    metadata = {**item, "source_sha256": hashlib.sha256(content).hexdigest(),
                "sha256_rgb": hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest(),
                "session": None}
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def prepare_dataset(per_class: int = 300, workers: int = 12, seed: int = SEED,
                    source_dir: Path = SOURCE_DIR, raw: Path = RAW_DATA_DIR,
                    processed: Path = PROCESSED_DATA_DIR, class_set: str = "six",
                    reuse_manifest: Path | None = None) -> dict:
    classes = CLASS_SETS[class_set]
    class_mapping = EXTENDED_MAPPING if class_set == "fifteen" else CLASS_MAPPING
    if workers < 1:
        raise ValueError("Worker count must be positive.")
    paths = [path.resolve() for path in (source_dir, raw, processed)]
    for index, path in enumerate(paths):
        for other in paths[index + 1:]:
            if path == other or path in other.parents or other in path.parents:
                raise ValueError("Cache, raw and processed directories must be separate and non-nested.")
    for path in (raw, processed):
        if path.exists() and any(child.name != ".gitkeep" for child in path.iterdir()):
            raise ValueError(f"Refusing to overwrite existing data: {path}")
    rows, annotations = load_source_index(source_dir, class_mapping)
    if reuse_manifest is not None:
        reusable = {item["image_id"] for item in json.loads(reuse_manifest.read_text())["samples"]}
        rows = [row for row in rows if row["label"] not in CLASS_MAPPING or Path(row["image_path"]).stem in reusable]
    selected = select_images(rows, annotations, per_class, seed, class_mapping)
    cache = source_dir / "downloads"
    cache.mkdir(exist_ok=True)
    completed = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(download_image, item, cache) for item in selected]
        for index, future in enumerate(as_completed(futures), 1):
            completed.append(future.result())
            if index % 30 == 0 or index == len(selected):
                print(f"Downloaded {index}/{len(selected)} hand crops", flush=True)
    # Check every image and subject before creating the dataset directories.
    subject_splits, image_splits, image_labels = {}, {}, {}
    for item in completed:
        split, label, digest = item["split"], item["class"], item["sha256_rgb"]
        if subject_splits.setdefault(item["subject_id"], split) != split:
            raise ValueError("Subject leakage detected.")
        if image_splits.setdefault(digest, split) != split or image_labels.setdefault(digest, label) != label:
            raise ValueError("Duplicate image leakage or conflicting labels detected.")
    manifest = {"dataset": f"HaGRID {len(classes)}-class hand crops", "repository": REPOSITORY,
                "revision": REVISION, "annotations_url": ANNOTATIONS_URL,
                "license_url": LICENSE_URL, "seed": seed, "classes": classes,
                "source_index_sha256": hashlib.sha256((source_dir / "annotations.csv").read_bytes()).hexdigest(),
                "annotations_sha256": hashlib.sha256((source_dir / ("selected_annotations.json" if class_set == "six" else "selected_annotations_15.json")).read_bytes()).hexdigest(),
                "class_mapping": class_mapping, "split_method": "official subject-disjoint splits, subsampled per class",
                "crop": {"size": 256, "context_per_side": 0.2}, "samples": [], "counts": {}}
    for split in SPLITS:
        for label in classes:
            (processed / split / label).mkdir(parents=True, exist_ok=True)
            (raw / label).mkdir(parents=True, exist_ok=True)
    for item in sorted(completed, key=lambda item: (item["split"], item["class"], item["image_id"])):
        relative = Path(item["class"]) / f"hagrid_{item['image_id']}.png"
        shutil.copy2(cache / f"{item['image_id']}.png", raw / relative)
        shutil.copy2(raw / relative, processed / item["split"] / relative)
        manifest["samples"].append({**item, "source": relative.as_posix(), "path": f"{item['split']}/{relative.as_posix()}"})
    for split in SPLITS:
        require_valid(inspect_dataset(processed / split, classes))
        manifest["counts"][split] = dict(Counter(item["class"] for item in completed if item["split"] == split))
    manifest_path = processed / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (raw / "source_manifest.json").write_text(manifest_path.read_text(encoding="utf-8"), encoding="utf-8")
    print("class          train    val   test")
    for label in classes:
        print(f"{label:12s}" + "".join(f" {manifest['counts'][split][label]:6d}" for split in SPLITS))
    print(f"Prepared {len(completed)} images from {len(subject_splits)} subjects.")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-class", type=int, default=300)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--raw", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--output", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--class-set", choices=CLASS_SETS, default="fifteen")
    parser.add_argument("--reuse-manifest", type=Path)
    args = parser.parse_args()
    try:
        prepare_dataset(args.per_class, args.workers, args.seed, args.source_dir, args.raw, args.output,
                        args.class_set, args.reuse_manifest)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
