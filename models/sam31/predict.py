"""Run text-prompted SAM 3.1 on the project's iNaturalist photos."""

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


CHECKPOINT = "appautomaton/sam3.1-multiplex-bf16-mlx"
REVISION = "c087cfe51bfaa98f4d272d416317ecdf5221b8b9"
PROMPTS = ("adult butterfly", "adult moth")
SCORE_THRESHOLD = 0.5
DUPLICATE_IOU = 0.8


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_photo(row, cache):
    photo_id = row["photo_id"]
    path = cache / f"{photo_id}.jpg"
    if path.is_file() and sha256(path) == row["sha256"]:
        return path

    partial = cache / f"{photo_id}.download"
    try:
        subprocess.run(
            ["curl", "-fLsS", "--connect-timeout", "15", "--max-time", "120",
             "--retry", "2", "--output", str(partial), "--", row["original_url"]],
            check=True,
        )
        if sha256(partial) != row["sha256"]:
            raise ValueError(f"Original checksum does not match for {photo_id}")
        partial.replace(path)
        return path
    finally:
        partial.unlink(missing_ok=True)


def box_iou(first, second):
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / (first_area + second_area - intersection)


def predict_photo(processor, path, row, output):
    from PIL import Image, ImageOps

    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    width, height = image.size
    candidates = []
    for prompt in PROMPTS:
        result = processor.predict(image, prompt)
        for box, score, mask in zip(
            result.detections.boxes, result.detections.scores, result.masks.data, strict=True
        ):
            left, top, right, bottom = map(float, box)
            if 0 <= left < right <= width and 0 <= top < bottom <= height:
                candidates.append(((left, top, right, bottom), float(score), prompt, mask))

    accepted = []
    for candidate in sorted(candidates, key=lambda item: item[1], reverse=True):
        box, _, prompt, _ = candidate
        if any(
            prompt != other[2] and box_iou(box, other[0]) >= DUPLICATE_IOU
            for other in accepted
        ):
            continue
        accepted.append(candidate)

    boxes, scores, masks, prompts = [], [], [], []
    for index, (box, score, prompt, mask) in enumerate(accepted, start=1):
        left, top, right, bottom = box
        boxes.append({
            "left": left / width,
            "top": top / height,
            "width": (right - left) / width,
            "height": (bottom - top) / height,
        })
        mask_path = Path("masks") / row["photo_id"] / f"{index:03}.png"
        (output / mask_path).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask).save(output / mask_path)
        masks.append(mask_path.as_posix())
        scores.append(score)
        prompts.append(prompt)

    return {
        "photo_id": row["photo_id"],
        "width": width,
        "height": height,
        "class_name": "butterfly",
        "coordinate_format": "normalized_left_top_width_height",
        "source_sha256": row["sha256"],
        "boxes": boxes,
        "scores": scores,
        "masks": masks,
        "prompts": prompts,
    }


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def run(args):
    with args.photos.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    if args.limit is not None:
        rows = rows[:args.limit]
    ids = [row["photo_id"] for row in rows]
    if not ids or len(ids) != len(set(ids)) or not all(p.isascii() and p.isdigit() for p in ids):
        raise ValueError("Expected nonempty, unique numeric photo IDs")
    args.cache.mkdir(parents=True, exist_ok=True)

    processor = None
    if not args.download_only:
        from mlx_cv.models.sam3 import SAM3Processor

        records = args.output / "records"
        records.mkdir(parents=True, exist_ok=True)
        settings = {
            "manifest_sha256": sha256(args.photos),
            "checkpoint": CHECKPOINT,
            "revision": REVISION,
            "weights_sha256": sha256(args.checkpoint / "model.safetensors") if args.checkpoint else None,
            "prompts": list(PROMPTS),
            "score_threshold": SCORE_THRESHOLD,
            "cross_prompt_duplicate_iou": DUPLICATE_IOU,
        }
        settings_path = args.output / "settings.json"
        if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
            raise ValueError("Run settings changed. Use a different --output directory.")
        write_json(settings_path, settings)
        processor = SAM3Processor.from_pretrained(
            args.checkpoint or CHECKPOINT, revision=REVISION, score_threshold=SCORE_THRESHOLD
        )

    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = []
        for row in rows:
            photo_id = row["photo_id"]
            record = None if processor is None else records / f"{photo_id}.json"
            future = None
            if record is None or not record.exists():
                future = pool.submit(download_photo, row, args.cache)
            pending.append((row, record, future))

        for index, (row, record, future) in enumerate(pending, start=1):
            if future is None:
                continue
            photo_id = row["photo_id"]
            try:
                path = future.result()
                if record is not None:
                    write_json(record, predict_photo(processor, path, row, args.output))
                print(f"[{index}/{len(rows)}] {photo_id}", flush=True)
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                failed.append(photo_id)
                print(f"[{index}/{len(rows)}] {photo_id}: {error}", flush=True)
    if failed:
        raise SystemExit(f"Failed on {len(failed)} photos. Rerun to retry: {', '.join(failed)}")

    if processor is not None:
        partial = args.output / "predictions.tmp"
        with partial.open("w", encoding="utf-8") as destination:
            for photo_id in ids:
                with (records / f"{photo_id}.json").open(encoding="utf-8") as source:
                    shutil.copyfileobj(source, destination)
        partial.replace(args.output / "predictions.jsonl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", type=Path, default=Path("data/photos.csv"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/sam31"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--download-only", action="store_true")
    run(parser.parse_args())
