"""Oracle reachability for the cross-episode pairs: what fraction of pairs is
graph-reachable within the step budget at all? Splits "execution loss" from
"budget ceiling" in the cross-episode results.

Uses the cross-episode start--goal pair sampling, then multi-source reverse BFS
from each goal set.

  python -m src.analysis.cross_oracle --num-eval 50 --seed 42
"""

import argparse
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

from ..common import load_paths
from ..graph import MemoryGraph

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="tworoom")
    ap.add_argument("--num-eval", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--frameskip", type=int, default=5)
    ap.add_argument("--budgets", type=int, nargs="+", default=[50, 100, 150, 200])
    ap.add_argument("--graph-file", default=None, help="explicit graph .npz path")
    args = ap.parse_args()

    paths = load_paths()
    lat_dir = Path(paths["latents_root"]) / args.env
    meta = np.load(lat_dir / "meta.npz")
    latents = np.load(lat_dir / "latents.npy", mmap_mode="r")
    if args.graph_file:
        z = np.load(args.graph_file)
        graph = MemoryGraph(
            node_of_frame=z["node_of_frame"], node_latent=z["node_latent"],
            edges_src=z["edges_src"], edges_dst=z["edges_dst"],
            edges_action=z["edges_action"], edges_frame=z["edges_frame"],
            eps=float(z["eps"]),
        )
        print(f"graph: {args.graph_file}  eps={graph.eps:.4f}  "
              f"nodes={graph.num_nodes}  edges={len(graph.edges_src)}")
    else:
        graph = MemoryGraph.load(Path(paths["graphs_root"]) / args.env)

    ep_col = meta["ep_idx"]
    n_rows = len(ep_col)
    rng = np.random.default_rng(args.seed)
    rows_a = rng.choice(n_rows, size=args.num_eval, replace=False)
    rows_b = np.empty_like(rows_a)
    for i, ra in enumerate(rows_a):
        while True:
            rb = int(rng.integers(n_rows))
            if ep_col[rb] != ep_col[ra]:
                rows_b[i] = rb
                break
    order = np.argsort(rows_a)
    rows_a, rows_b = rows_a[order], rows_b[order]

    base_env = args.env.split("_")[0]
    if base_env == "tworoom":
        pos = meta["pos_agent"]
        wall_x = 112.0
        hard = (pos[rows_a, 0] - wall_x) * (pos[rows_b, 0] - wall_x) < 0
        hard_name = "cross-room"
    else:
        gt_col = {"reacher": "qpos", "pusht": "state", "cube": "qpos"}[base_env]
        g = meta[gt_col]
        if args.env == "reacher":
            d = np.abs(g[rows_a] - g[rows_b]) % (2 * np.pi)
            d = np.minimum(d, 2 * np.pi - d).sum(axis=1)
        else:
            d = np.linalg.norm(g[rows_a] - g[rows_b], axis=1)
        hard = d > np.median(d)
        hard_name = "far-half"
    cross_room = hard

    n = graph.num_nodes
    adj_rev = sp.csr_matrix(
        (np.ones(len(graph.edges_src), dtype=np.int32),
         (graph.edges_dst, graph.edges_src)), shape=(n, n),
    )

    hops = np.full(args.num_eval, np.inf)
    for i, (ra, rb) in enumerate(zip(rows_a, rows_b)):
        z_goal = latents[rb].astype(np.float32)
        d = np.linalg.norm(graph.node_latent - z_goal[None], axis=1)
        thr = max(graph.eps, float(d.min()) + 1e-6)
        goal_nodes = np.nonzero(d <= thr)[0]
        start_node = graph.node_of_frame[ra]
        dist = dijkstra(adj_rev, unweighted=True, indices=goal_nodes,
                        min_only=True)
        hops[i] = dist[start_node]

    print(f"pairs: {args.num_eval}  ({hard_name} {cross_room.sum()})")
    if not np.isfinite(hops).any():
        print("graph hops: ALL PAIRS UNREACHABLE on the directed graph")
        for b in args.budgets:
            print(f"oracle reachable within budget {b:4d}:   0.0%  ({hard_name} 0.0%)")
        return
    print(f"graph hops: median={np.median(hops[np.isfinite(hops)]):.0f}  "
          f"p90={np.quantile(hops[np.isfinite(hops)], 0.9):.0f}  "
          f"unreachable={np.isinf(hops).sum()}")
    for b in args.budgets:
        ok = (hops * args.frameskip) <= b
        ok_cross = ok[cross_room].mean() * 100 if cross_room.any() else float("nan")
        print(f"oracle reachable within budget {b:4d}: {ok.mean() * 100:5.1f}%  "
              f"({hard_name} {ok_cross:.1f}%)")

if __name__ == "__main__":
    main()
