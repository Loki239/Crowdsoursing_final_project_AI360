"""Fill submission-template.jsonl with boxes from qwen_raw.jsonl (keeps template order and fields).

Usage: python make_submission.py --template data/submission-template.jsonl --pred out/qwen_raw.jsonl --out out/submission_qwen.jsonl
"""
import argparse, json

ap = argparse.ArgumentParser()
ap.add_argument("--template", required=True)
ap.add_argument("--pred", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

pred = {}
for l in open(a.pred):
    if l.strip():
        r = json.loads(l)
        pred[r["photo_id"]] = r

n_box = n_err = n_miss = 0
with open(a.out, "w") as f:
    for l in open(a.template):
        if not l.strip():
            continue
        t = json.loads(l)
        p = pred.get(t["photo_id"])
        if p is None:
            t["boxes"], t["error"] = None, "not processed"; n_miss += 1
        elif p.get("error"):
            t["boxes"], t["error"] = None, p["error"]; n_err += 1
        else:
            t["boxes"], t["error"] = p["boxes"], None; n_box += len(p["boxes"])
        f.write(json.dumps(t, ensure_ascii=False) + "\n")
print(f"boxes={n_box} errors={n_err} missing={n_miss} -> {a.out}")
