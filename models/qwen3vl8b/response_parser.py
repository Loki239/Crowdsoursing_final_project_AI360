"""Parse complete Qwen JSON responses; never salvage a truncated generation."""
import json
import math
import re


def parse(text):
    text = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.S)
    if fenced:
        text = fenced.group(1)
    items = json.loads(text)
    if not isinstance(items, list):
        raise ValueError("Model response must be a JSON list")
    boxes = []
    for item in items:
        box = item.get("bbox_2d") if isinstance(item, dict) else item
        if not isinstance(box, list) or len(box) != 4:
            raise ValueError("Each bbox_2d must contain four coordinates")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in box):
            raise ValueError("Box coordinates must be finite numbers")
        boxes.append([float(v) for v in box])
    return boxes
