"""Run text-prompted OWLv2 on the project's iNaturalist photos."""

import argparse
import csv
import json
import shutil
from pathlib import Path
from types import MethodType

import torch
from PIL import Image, ImageOps
from transformers import Owlv2ForObjectDetection, Owlv2Processor
from transformers.models.owlv2.modeling_owlv2 import Owlv2Attention

from models.sam31.predict import box_iou, download_photo, sha256, write_json


CHECKPOINT = "google/owlv2-base-patch16-ensemble"
REVISION = "cfd3195ba4ea9592eec887ded089f4c08eff231d"
WEIGHTS_SHA256 = "e1e130b9e404cf91a75ad45644c1da9d7fa5284085eecc864266a6923efb99e7"
PROMPTS = ("adult butterfly", "adult moth")
SCORE_THRESHOLD = 0.1
NMS_IOU = 0.5


def vision_attention(module, hidden_states, attention_mask=None, causal_attention_mask=None, output_attentions=False):
    if attention_mask is not None or causal_attention_mask is not None or output_attentions:
        return Owlv2Attention.forward(
            module, hidden_states, attention_mask, causal_attention_mask, output_attentions
        )

    batch, length, channels = hidden_states.shape
    query = module._shape(module.q_proj(hidden_states), length, batch)
    key = module._shape(module.k_proj(hidden_states), length, batch)
    value = module._shape(module.v_proj(hidden_states), length, batch)
    output = torch.nn.functional.scaled_dot_product_attention(query, key, value)
    return module.out_proj(output.transpose(1, 2).reshape(batch, length, channels)), None


@torch.inference_mode()
def predict_photo(model, processor, path, row):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    width, height = image.size
    text = [list(PROMPTS)]
    inputs = processor(text=text, images=image, return_tensors="pt")
    result = processor.post_process_grounded_object_detection(
        outputs=model(**inputs),
        target_sizes=[(height, width)],
        threshold=SCORE_THRESHOLD,
        text_labels=text,
    )[0]

    accepted = []
    for index in result["scores"].argsort(descending=True).tolist():
        left, top, right, bottom = result["boxes"][index].tolist()
        box = (max(0, left), max(0, top), min(width, right), min(height, bottom))
        if box[0] >= box[2] or box[1] >= box[3]:
            continue
        if any(box_iou(box, item[0]) >= NMS_IOU for item in accepted):
            continue
        accepted.append((box, result["scores"][index].item(), result["text_labels"][index]))

    return {
        "photo_id": row["photo_id"],
        "width": width,
        "height": height,
        "class_name": "butterfly",
        "coordinate_format": "normalized_left_top_width_height",
        "source_sha256": row["sha256"],
        "boxes": [
            {
                "left": left / width,
                "top": top / height,
                "width": (right - left) / width,
                "height": (bottom - top) / height,
            }
            for (left, top, right, bottom), _, _ in accepted
        ],
        "scores": [score for _, score, _ in accepted],
        "prompts": [prompt for _, _, prompt in accepted],
    }


def run(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    with args.photos.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))[:args.limit]
    ids = [row["photo_id"] for row in rows]
    if not ids or len(ids) != len(set(ids)) or not all(p.isascii() and p.isdigit() for p in ids):
        raise ValueError("Expected nonempty, unique numeric photo IDs")
    if args.checkpoint and sha256(args.checkpoint / "model.safetensors") != WEIGHTS_SHA256:
        raise ValueError("Local weights do not match the pinned OWLv2 checkpoint")

    records = args.output / "records"
    records.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    settings = {
        "manifest_sha256": sha256(args.photos),
        "checkpoint": CHECKPOINT,
        "revision": REVISION,
        "weights_sha256": WEIGHTS_SHA256,
        "prompts": list(PROMPTS),
        "score_threshold": SCORE_THRESHOLD,
        "nms_iou": NMS_IOU,
        "vision_attention": "torch_sdpa_float32",
    }
    settings_path = args.output / "settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text(encoding="utf-8")) != settings:
        raise ValueError("Run settings changed. Use a different --output directory.")
    write_json(settings_path, settings)

    model_path = args.checkpoint or CHECKPOINT
    processor = Owlv2Processor.from_pretrained(model_path, revision=REVISION, use_fast=False)
    model = Owlv2ForObjectDetection.from_pretrained(model_path, revision=REVISION).eval()
    for layer in model.owlv2.vision_model.encoder.layers:
        layer.self_attn.forward = MethodType(vision_attention, layer.self_attn)

    for index, row in enumerate(rows, start=1):
        photo_id = row["photo_id"]
        record = records / f"{photo_id}.json"
        if record.exists():
            continue
        path = download_photo(row, args.cache)
        write_json(record, predict_photo(model, processor, path, row))
        print(f"[{index}/{len(rows)}] {photo_id}", flush=True)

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
    parser.add_argument("--output", type=Path, default=Path("runs/owlv2"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--limit", type=int)
    run(parser.parse_args())
