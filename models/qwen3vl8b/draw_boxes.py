"""Draw predicted boxes for a visual spot-check.
Usage: python draw_boxes.py --pred out/qwen_raw.jsonl --images images --out out/vis [--n 30]
"""
import argparse, json
from pathlib import Path
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("--pred", required=True)
ap.add_argument("--images", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=30)
a = ap.parse_args()
Path(a.out).mkdir(parents=True, exist_ok=True)
for i, l in enumerate(open(a.pred)):
    if i >= a.n:
        break
    r = json.loads(l)
    im = Image.open(Path(a.images) / f"{r['photo_id']}.jpg").convert("RGB")
    d = ImageDraw.Draw(im)
    for b in r.get("boxes") or []:
        x, y = b["left"] * im.width, b["top"] * im.height
        d.rectangle([x, y, x + b["width"] * im.width, y + b["height"] * im.height],
                    outline=(255, 0, 0), width=max(3, im.width // 300))
    im.thumbnail((800, 800))
    im.save(Path(a.out) / f"{r['photo_id']}.jpg")
