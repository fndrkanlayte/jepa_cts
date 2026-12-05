"""Offline eps selection rule, codified.

Given prebuilt graphs graphs/<env>/graph_q{Q}.npz, pick the smallest
quantile whose directed-reachability oracle covers >= `reach` of sampled
task-family start--goal pairs within `budget`, subject to safety:
zero hard-straddle merges (env-specific, e.g. wall) and merged-node GT
spread p95 <= `spread_tol`.

With --predictor-audit, the frozen model is loaded and the compile-time
predictor edge audit is reported per graph as an extra gate (single-step
realizability of every recorded edge); it does not change the eps choice.

  python -m src.analysis.select_eps --env tworoom --family cross \
      --budget 100 --reach 0.9 --spread-tol 16 [--predictor-audit]
"""

import argparse
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

from ..common import load_paths
from ..rewards import node_gt_mean

GT_COL = {"tworoom": "pos_agent", "reacher": "qpos", "pusht": "state", "cube": "qpos"}

def sample_pairs(meta, n, seed, family):
    ep = meta["ep_idx"]
    rng = np.random.default_rng(seed)
    rows_a = rng.choice(len(ep), size=n, replace=False)
    rows_b = np.empty_like(rows_a)
    if family == "cross":
        for i, ra in enumerate(rows_a):
            while True:
                rb = int(rng.integers(len(ep)))
                if ep[rb] != ep[ra]:
                    rows_b[i] = rb
                    break
    else:
        rows_b = np.minimum(rows_a + 25, len(ep) - 1)
    return rows_a, rows_b

def evaluate_graph(gfile, latents, meta, rows_a, rows_b, budget, frameskip,
                   spread_tol, env):
    z = np.load(gfile)
    lab, nl = z["node_of_frame"], z["node_latent"]
    m = int(lab.max()) + 1
    eps = float(z["eps"])

    adj_rev = sp.csr_matrix((np.ones(len(z["edges_src"]), np.int32),
                             (z["edges_dst"], z["edges_src"])), shape=(m, m))
    ok = 0
    for ra, rb in zip(rows_a, rows_b):
        zg = latents[rb].astype(np.float32)
        d = np.linalg.norm(nl - zg[None], axis=1)
        goal = np.nonzero(d <= max(eps, d.min() + 1e-6))[0]
        dist = dijkstra(adj_rev, unweighted=True, indices=goal, min_only=True)
        if dist[lab[ra]] * frameskip <= budget:
            ok += 1
    reach = ok / len(rows_a)

    gt = meta[GT_COL[env.split("_")[0]]]
    gt = gt[:, :2] if gt.ndim > 1 else gt[:, None]
    c = node_gt_mean(lab, gt, m)
    spread = np.linalg.norm(gt - c[lab], axis=1)
    multi = np.bincount(lab, minlength=m) > 1
    p95 = float(np.quantile(spread[multi[lab]], 0.95)) if multi.any() else 0.0
    straddle = 0
    if env.split("_")[0] == "tworoom":
        pos = meta["pos_agent"]
        left = (pos[:, 0] < 104) & (pos[:, 1] < 140)
        right = (pos[:, 0] > 120) & (pos[:, 1] < 140)
        hl = np.zeros(m, bool); hl[lab[left]] = True
        hr = np.zeros(m, bool); hr[lab[right]] = True
        straddle = int((hl & hr).sum())
    return {"eps": eps, "reach": reach, "spread_p95": p95, "straddle": straddle,
            "safe": straddle == 0 and p95 <= spread_tol}

def audit_graph(gfile, model, device="cpu"):
    """Predictor single-step edge audit (gate f): the distribution of
    ||pred(c(u), a_e) - c(v)|| over recorded edges, read against eps."""
    from ..graph import MemoryGraph
    from . import edge_audit

    z = np.load(gfile)
    g = MemoryGraph(
        node_of_frame=z["node_of_frame"], node_latent=z["node_latent"],
        edges_src=z["edges_src"], edges_dst=z["edges_dst"],
        edges_action=z["edges_action"], edges_frame=z["edges_frame"],
        eps=float(z["eps"]),
    )
    resid = edge_audit.edge_residuals(model, g, device=device)
    return edge_audit.summarize(resid, g.eps)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--family", choices=["official", "cross"], default="cross")
    ap.add_argument("--budget", type=int, default=100)
    ap.add_argument("--reach", type=float, default=0.9)
    ap.add_argument("--spread-tol", type=float, default=16.0)
    ap.add_argument("--num-pairs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--frameskip", type=int, default=5)
    ap.add_argument("--predictor-audit", action="store_true",
                    help="also run the compile-time predictor edge audit (gate f)")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    paths = load_paths()
    lat_dir = Path(paths["latents_root"]) / args.env
    latents = np.load(lat_dir / "latents.npy", mmap_mode="r")
    meta = np.load(lat_dir / "meta.npz")
    rows_a, rows_b = sample_pairs(meta, args.num_pairs, args.seed, args.family)

    model = None
    if args.predictor_audit:
        from ..common import load_lewm
        model = load_lewm(args.env, device=args.device)

    def _qval(p):
        v = float(p.stem.split("q")[-1])
        return v / 100 if v > 1 else v

    gdir = Path(paths["graphs_root"]) / args.env
    cands = sorted(gdir.glob("graph_q*.npz"), key=_qval)
    chosen = None
    for g in cands:
        r = evaluate_graph(g, latents, meta, rows_a, rows_b, args.budget,
                           args.frameskip, args.spread_tol, args.env)
        flag = "SAFE" if r["safe"] else "UNSAFE"
        hit = "<- SELECT" if (chosen is None and r["reach"] >= args.reach and r["safe"]) else ""
        print(f"{g.name}: eps={r['eps']:.4f} reach={r['reach']:.2%} "
              f"spread_p95={r['spread_p95']:.2f} straddle={r['straddle']} [{flag}] {hit}")
        if model is not None:
            a = audit_graph(g, model, args.device)
            print(f"    edge audit: p90={a['p90']:.3f} p90/eps={a['ratio_p90_eps']:.2f} "
                  f"frac>eps={a['frac_gt_eps']:.2%} (n={a['n_edges']})")
        if hit:
            chosen = g
    if chosen is None:
        print("NO CANDIDATE satisfies the rule -> family is not serviceable "
              "(decline, as for PushT cross) or build larger-eps graphs.")
    else:
        print(f"SELECTED: {chosen}")

if __name__ == "__main__":
    main()
