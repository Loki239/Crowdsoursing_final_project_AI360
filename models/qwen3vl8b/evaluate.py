"""Precision / Recall / F1 of predicted boxes vs. ground truth at IoU >= threshold.

Both files: jsonl with {"photo_id": ..., "boxes": [...]}; boxes either normalized
{"left","top","width","height"} (team/course format) or [x1, y1, x2, y2] — same space in both files.
Only photo_ids present in --gt are scored.
Matching: greedy per photo — all (pred, gt) pairs sorted by IoU desc, each box used at most once.
If predictions carry "scores" (parallel list), AP@IoU is reported as well.

Usage: python evaluate.py --gt gt.jsonl --pred pred.jsonl [--iou 0.5]
"""
import argparse, json


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def match(preds, gts, thr):
    pairs = sorted(((iou(p, g), i, j) for i, p in enumerate(preds) for j, g in enumerate(gts)), reverse=True)
    up, ug, matched = set(), set(), []
    for v, i, j in pairs:
        if v < thr:
            break
        if i in up or j in ug:
            continue
        up.add(i); ug.add(j); matched.append((i, j, v))
    return matched


def to_xyxy(b):
    """Accept {left,top,width,height} (normalized) or [x1,y1,x2,y2]."""
    if isinstance(b, dict):
        return [b["left"], b["top"], b["left"] + b["width"], b["top"] + b["height"]]
    return list(b)


def load(path):
    d = {}
    for l in open(path):
        if l.strip():
            r = json.loads(l)
            bx = r.get("boxes") or []
            r["scores"] = r.get("scores") or ([b.get("score") for b in bx] if bx and isinstance(bx[0], dict) and "score" in bx[0] else None)
            r["boxes"] = [to_xyxy(b) for b in bx]
            d[str(r["photo_id"])] = r
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--min-score", type=float, default=None, help="drop pred boxes with score below this")
    a = ap.parse_args()
    gt, pr = load(a.gt), load(a.pred)
    if a.min_score is not None:
        for r in pr.values():
            if r.get("scores"):
                keep = [i for i, v in enumerate(r["scores"]) if v >= a.min_score]
                r["boxes"] = [r["boxes"][i] for i in keep]; r["scores"] = [r["scores"][i] for i in keep]

    tp = fp = fn = 0
    ious, img_exact, empty_ok, empty_total = [], 0, 0, 0
    scored = []  # (score, is_tp) for AP
    missing = [pid for pid in gt if pid not in pr]
    for pid, g in gt.items():
        gb = g.get("boxes") or []
        pb = (pr.get(pid) or {}).get("boxes") or []
        m = match(pb, gb, a.iou)
        tp += len(m); fp += len(pb) - len(m); fn += len(gb) - len(m)
        ious += [v for *_, v in m]
        img_exact += (len(m) == len(gb) == len(pb))
        if not gb:
            empty_total += 1; empty_ok += not pb
        sc = (pr.get(pid) or {}).get("scores")
        if sc:
            hit = {i for i, _, _ in m}
            scored += [(sc[i], i in hit) for i in range(len(pb))]

    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    print(f"photos: {len(gt)}  (missing in pred: {len(missing)})")
    print(f"IoU threshold: {a.iou}")
    print(f"TP={tp}  FP={fp}  FN={fn}")
    print(f"Precision = {P:.4f}\nRecall    = {R:.4f}\nF1        = {F:.4f}")
    print(f"mean IoU of matched = {sum(ious) / len(ious):.4f}" if ious else "mean IoU of matched = n/a")
    print(f"photos fully correct = {img_exact}/{len(gt)}")
    if empty_total:
        print(f"empty-GT photos predicted empty = {empty_ok}/{empty_total}")
    if scored:
        scored.sort(key=lambda x: -x[0])
        npos, ctp, ap_, prev_r = tp + fn, 0, 0.0, 0.0
        for k, (_, hit) in enumerate(scored, 1):
            if hit:
                ctp += 1
                r = ctp / npos
                ap_ += (r - prev_r) * (ctp / k); prev_r = r
        print(f"AP@{a.iou} = {ap_:.4f}")


if __name__ == "__main__":
    main()
