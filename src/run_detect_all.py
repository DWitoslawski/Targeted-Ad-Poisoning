"""
run_detect_all.py - runs detect.py over every poison file in data/processed/poison/
that doesn't already have a result in results/detect/. CPU only; safe to rerun.

The target is read from the poison filename (the same tag scheme as run_attack_task.sh).
"""
import glob
import os
import re
import subprocess
import sys

TAG_RE = re.compile(r"^(?:gradient_(?:mf|cnn|gbdt)|random)_(?P<target>[a-zA-Z]+)_")

poison_dir = "data/processed/poison"
out_dir = "results/detect"
os.makedirs(out_dir, exist_ok=True)

for path in sorted(glob.glob(os.path.join(poison_dir, "*.npz"))):
    tag = os.path.basename(path)[:-len(".npz")]
    out = os.path.join(out_dir, f"{tag}.json")
    if os.path.exists(out):
        continue
    m = TAG_RE.match(tag)
    if not m:
        print(f"skip (unparsed name): {tag}", file=sys.stderr)
        continue
    cmd = [sys.executable, "detect.py", "--target", m.group("target"),
           "--poison", path, "--out", out]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
