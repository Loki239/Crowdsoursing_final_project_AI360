"""Butterfly/moth detection with Qwen3-VL (MLX, local).

Qwen3-VL returns boxes in a 0..1000 grid relative to the frame; we output them in the
team/course format: normalized {"left","top","width","height"} (frame after EXIF rotation).

Usage:
  python qwen_detect.py --data data/dataset.jsonl --images images --out out/qwen_raw.jsonl [--limit N]
Resumable: photos already present in --out are skipped.
"""
import argparse, json, time
from pathlib import Path

from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from response_parser import parse

PROMPT = (
    "Find every adult butterfly and every adult moth in this image (each individual insect separately). "
    "Do not include caterpillars, pupae, eggs, or other insects. "
    "Output a JSON list like "
    '[{"bbox_2d": [x1, y1, x2, y2], "label": "butterfly"}], '
    "with a tight box around each insect including its wings and body. "
    "If there are none, output []."
)

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--images", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="mlx-community/Qwen3-VL-8B-Instruct-4bit")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--max-pixels", type=int, default=1024 * 1024)
ap.add_argument("--max-tokens", type=int, default=512)
args = ap.parse_args()
if args.max_tokens <= 0:
    ap.error("--max-tokens must be positive")

rows = [json.loads(l) for l in open(args.data) if l.strip()]
if args.limit:
    rows = rows[: args.limit]
out = Path(args.out)
done = set()
if out.exists():
    done = {json.loads(l)["photo_id"] for l in out.open() if l.strip()}

model, processor = load(args.model)
config = model.config
# cap image resolution to keep memory/time reasonable on 16GB
ip = getattr(processor, "image_processor", None)
if ip is not None:
    for k in ("max_pixels",):
        if hasattr(ip, k):
            setattr(ip, k, args.max_pixels)
    if hasattr(ip, "size") and isinstance(ip.size, dict) and "longest_edge" in ip.size:
        ip.size["longest_edge"] = args.max_pixels

prompt = apply_chat_template(processor, config, PROMPT, num_images=1)


with out.open("a") as f:
    for i, r in enumerate(rows):
        pid = r["photo_id"]
        if pid in done:
            continue
        img = Path(args.images) / f"{pid}.jpg"
        meta = json.loads((Path(args.images) / f"{pid}.json").read_text())
        W, H = meta["width"], meta["height"]
        t0 = time.time()
        rec = {"photo_id": pid, "width": W, "height": H,
               "processor_image_size": str(getattr(ip, "size", None)),
               "processor_max_pixels": getattr(ip, "max_pixels", None)}
        text = None
        try:
            res = generate(model, processor, prompt, [str(img)], max_tokens=args.max_tokens, temperature=0.0, verbose=False)
            text = res.text if hasattr(res, "text") else str(res)
            rec["max_tokens"] = args.max_tokens
            for field in ("generation_tokens", "prompt_tokens", "finish_reason"):
                value = getattr(res, field, None)
                if value is not None:
                    rec[field] = value
            if rec.get("finish_reason") == "length":
                raise ValueError("Generation reached max_tokens before completion")
            norm = parse(text)
            boxes = []
            for x1, y1, x2, y2 in norm:
                x1, x2 = sorted((x1, x2)); y1, y2 = sorted((y1, y2))
                x1, y1 = max(0.0, x1 / 1000), max(0.0, y1 / 1000)
                x2, y2 = min(1.0, x2 / 1000), min(1.0, y2 / 1000)
                if x2 - x1 > 0.002 and y2 - y1 > 0.002:
                    boxes.append({"left": round(x1, 4), "top": round(y1, 4),
                                  "width": round(x2 - x1, 4), "height": round(y2 - y1, 4)})
            rec.update(boxes=boxes, error=None, raw=text)
        except Exception as e:
            rec.update(boxes=None, error=repr(e), raw=text)
        rec["seconds"] = round(time.time() - t0, 2)
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        print(f"[{i + 1}/{len(rows)}] {pid}: {len(rec['boxes'] or [])} boxes, {time.time() - t0:.1f}s", flush=True)
