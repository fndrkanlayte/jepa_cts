"""Velocity-aliasing diagnostic: within-merged-node qvel spread vs dataset
qvel scale. A large ratio means velocity-blind merging, so per-block predictor
grounding is required for deep stitched paths.

  python scripts/check_velocity_aliasing.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load_paths
from src.rewards import node_gt_mean

paths = load_paths()
graphs = Path(paths["graphs_root"])
latents = Path(paths["latents_root"])

CASES = [
    ("reacher q75", graphs / "reacher" / "graph_q0.75.npz",
     latents / "reacher" / "meta.npz", "qvel"),
    ("reacher q25", graphs / "reacher" / "graph_q25.npz",
     latents / "reacher" / "meta.npz", "qvel"),
]

for name, gpath, mpath, col in CASES:
    if not Path(gpath).exists():
        print(f"{name}: graph file missing, skip")
        continue
    z = np.load(gpath)
    meta = np.load(mpath)
    v = meta[col].astype(np.float64)
    lab = z["node_of_frame"]
    m = int(lab.max()) + 1
    c = node_gt_mean(lab, v, m)
    sp = np.linalg.norm(v - c[lab], axis=1)
    multi = np.bincount(lab, minlength=m) > 1
    s = sp[multi[lab]]
    scale = np.linalg.norm(v - v.mean(0), axis=1)
    print(f"{name}: merged-node {col} spread p50={np.median(s):.3f} "
          f"p95={np.quantile(s, 0.95):.3f} | dataset {col} scale "
          f"p50={np.median(scale):.3f} | ratio p50={np.median(s) / np.median(scale):.2f}")
