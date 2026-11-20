"""Download iNaturalist photos listed in a jsonl, downscale to max side 1600, keep original size in a manifest."""
import json, sys, io, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image

src, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)
rows = [json.loads(l) for l in src.open() if l.strip()]
MAX_SIDE = 1600


def fetch(r):
    pid = r["photo_id"]
    dst = out_dir / f"{pid}.jpg"
    meta = out_dir / f"{pid}.json"
    if dst.exists() and meta.exists():
        return pid, None
    try:
        req = urllib.request.Request(r["photo_url"], headers={"User-Agent": "butterfly-eval/1.0"})
        data = urllib.request.urlopen(req, timeout=60).read()
        im = Image.open(io.BytesIO(data))
        from PIL import ImageOps
        im = ImageOps.exif_transpose(im).convert("RGB")
        W, H = im.size
        im.thumbnail((MAX_SIDE, MAX_SIDE))
        im.save(dst, quality=92)
        meta.write_text(json.dumps({"width": W, "height": H}))
        return pid, None
    except Exception as e:
        return pid, repr(e)


with ThreadPoolExecutor(16) as ex:
    errs = [(p, e) for p, e in ex.map(fetch, rows) if e]
print(f"done {len(rows) - len(errs)}/{len(rows)}")
for p, e in errs:
    print("ERR", p, e)
