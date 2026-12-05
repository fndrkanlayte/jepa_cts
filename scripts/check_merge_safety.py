"""Merge-spread and wall-straddle safety check for eps-sweep graphs."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load_paths
from src.rewards import node_gt_mean

paths = load_paths()
latents = Path(paths["latents_root"])
graphs = Path(paths["graphs_root"])

meta = np.load(latents / "tworoom" / "meta.npz")
pos = meta["pos_agent"]

for q in ["0.5", "0.75", "0.9"]:
    z = np.load(graphs / "tworoom" / f"graph_q{q}.npz")
    lab = z["node_of_frame"]
    m = int(lab.max()) + 1
    centroid = node_gt_mean(lab, pos, m)
    spread = np.linalg.norm(pos - centroid[lab], axis=1)
    multi = np.bincount(lab, minlength=m) > 1
    sp = spread[multi[lab]]
    left = (pos[:, 0] < 104) & (pos[:, 1] < 140)
    right = (pos[:, 0] > 120) & (pos[:, 1] < 140)
    has_l = np.zeros(m, bool)
    has_l[lab[left]] = True
    has_r = np.zeros(m, bool)
    has_r[lab[right]] = True
    straddle = int((has_l & has_r).sum())
    print(f"q{q}: eps={float(z['eps']):.4f}  spread p50={np.median(sp):.3f} "
          f"p95={np.quantile(sp, 0.95):.3f} max={sp.max():.2f} "
          f"| wall-straddle nodes: {straddle}/{m}")
