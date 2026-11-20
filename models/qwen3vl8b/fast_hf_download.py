"""Download a HF repo with many parallel HTTP range requests (for slow per-connection links).
Usage: python fast_hf_download.py <repo_id> <local_dir> [connections]
"""
import sys, os, json, urllib.request
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfApi

repo, dst = sys.argv[1], sys.argv[2]
conns = int(sys.argv[3]) if len(sys.argv) > 3 else 32
CHUNK = 16 * 1024 * 1024
os.makedirs(dst, exist_ok=True)
info = HfApi().model_info(repo, files_metadata=True)
base = f"https://huggingface.co/{repo}/resolve/main/"


def get_range(url, path, start, end):
    for attempt in range(20):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "dl/1.0"})
            data = urllib.request.urlopen(req, timeout=60).read()
            if len(data) != end - start + 1:
                raise IOError("short read")
            with open(path, "r+b") as f:
                f.seek(start); f.write(data)
            return len(data)
        except Exception:
            continue
    raise RuntimeError(f"failed {url} {start}")


jobs = []
for s in info.siblings:
    path = os.path.join(dst, s.rfilename)
    size = s.size
    done_marker = path + ".done"
    if os.path.exists(done_marker):
        continue
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.truncate(size)
    for st in range(0, size, CHUNK):
        jobs.append((base + s.rfilename, path, st, min(size, st + CHUNK) - 1))
    if size == 0:
        open(done_marker, "w").close()

total = sum(j[3] - j[2] + 1 for j in jobs)
got = 0
with ThreadPoolExecutor(conns) as ex:
    for n in ex.map(lambda j: get_range(*j), jobs):
        got += n
        print(f"\r{got / 1e6:.0f}/{total / 1e6:.0f} MB", end="", flush=True)
for s in info.siblings:
    open(os.path.join(dst, s.rfilename) + ".done", "w").close()
print("\nOK")
