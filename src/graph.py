"""build the empirical MDP graph from cached latents.

Pipeline:
  1. ε auto-tuning: cross-trajectory 1-NN distance distribution -> quantile (p25).
  2. Node merging: union-find over pairs with ||z_i - z_j|| < ε  (identity merge ONLY).
  3. Dynamics edges: ONLY real transitions (t -> t + frameskip) within an episode,
     action block = action[t : t+frameskip].reshape(-1). k-NN never fabricates edges.
  4. Output: CSR adjacency over super-nodes + per-edge action blocks.

Usage:
  python -m src.graph --env tworoom [--eps-quantile 0.25] [--stride 1]
"""

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .common import load_env_config, load_paths

def knn_index(latents: np.ndarray, exact: bool | None = None):
    """Flat (exact) index for small N, IVF (approximate) for large N."""
    import faiss

    n, d = latents.shape
    latents = np.ascontiguousarray(latents.astype(np.float32))
    if exact is True or (exact is None and n <= 100_000):
        index = faiss.IndexFlatL2(d)
        index.add(latents)
        return index
    nlist = int(4 * np.sqrt(n))
    quantizer = faiss.IndexFlatL2(d)
    index = faiss.IndexIVFFlat(quantizer, d, nlist)
    rng = np.random.default_rng(0)
    sample = latents[rng.choice(n, size=min(100_000, n), replace=False)]
    index.train(sample)
    index.add(latents)
    index.nprobe = 32
    return index

@dataclass
class MemoryGraph:
    node_of_frame: np.ndarray
    node_latent: np.ndarray
    edges_src: np.ndarray
    edges_dst: np.ndarray
    edges_action: np.ndarray
    edges_frame: np.ndarray
    eps: float

    @property
    def num_nodes(self) -> int:
        return len(self.node_latent)

    def save(self, out_dir: Path):
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_dir / "graph.npz",
            node_of_frame=self.node_of_frame,
            node_latent=self.node_latent,
            edges_src=self.edges_src,
            edges_dst=self.edges_dst,
            edges_action=self.edges_action,
            edges_frame=self.edges_frame,
            eps=np.float64(self.eps),
        )

    @classmethod
    def load(cls, out_dir: Path) -> "MemoryGraph":
        z = np.load(out_dir / "graph.npz")
        return cls(
            node_of_frame=z["node_of_frame"], node_latent=z["node_latent"],
            edges_src=z["edges_src"], edges_dst=z["edges_dst"],
            edges_action=z["edges_action"], edges_frame=z["edges_frame"],
            eps=float(z["eps"]),
        )

def tune_eps(latents: np.ndarray, ep_idx: np.ndarray, quantile: float,
             sample: int = 20000, seed: int = 0) -> float:
    """ε = quantile of the cross-trajectory 1-NN distance distribution.

    For each sampled frame, find its nearest neighbour belonging to a DIFFERENT
    episode; take the given quantile of those distances.
    """
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(latents), size=min(sample, len(latents)), replace=False)

    index = knn_index(latents, exact=True)
    dist, nbr = index.search(np.ascontiguousarray(latents[idx]), 64)
    dist = np.sqrt(np.maximum(dist, 0.0))

    cross = ep_idx[nbr] != ep_idx[idx][:, None]
    has = cross.any(axis=1)
    first = cross[has].argmax(axis=1)
    d1nn = dist[has, first]
    eps = float(np.quantile(d1nn, quantile))
    print(f"  eps tuning: {has.sum()} samples with cross-episode NN, "
          f"q{quantile:.2f} -> eps={eps:.4f} (median={np.median(d1nn):.4f})")
    return eps

def merge_nodes(latents: np.ndarray, eps: float, knn: int = 16) -> np.ndarray:
    """Merge frames closer than ε into super-nodes. Returns (N,) labels 0..M-1.

    Equivalent to union-find over ε-close pairs: connected components of the
    ε-thresholded k-NN graph. Pairs beyond the k-th neighbour are only merged
    transitively, which is the standard approximation.
    """
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    n, d = latents.shape
    t0 = time.time()
    index = knn_index(latents)
    dist, nbr = index.search(np.ascontiguousarray(latents.astype(np.float32)), knn)
    nbr = np.where(nbr < 0, np.arange(n)[:, None], nbr)
    dist = np.sqrt(np.maximum(dist, 0.0))

    within = dist < eps
    rows = np.repeat(np.arange(n, dtype=np.int64), within.sum(axis=1))
    cols = nbr[within]
    adj = sp.csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n))
    n_comp, labels = connected_components(adj, directed=True, connection="weak")
    print(f"  merged {n} frames -> {n_comp} super-nodes ({time.time() - t0:.1f}s)")
    return labels

def build_graph(latents: np.ndarray, actions: np.ndarray, ep_idx: np.ndarray,
                ep_offset: np.ndarray, ep_len: np.ndarray,
                frameskip: int, eps: float, stride: int = 1) -> MemoryGraph:
    """Edges: every frame t with t+frameskip inside the same episode.

    stride>1 subsamples source frames (t = offset, offset+stride, ...) to thin
    near-duplicate edges; default keeps all real transitions.
    """
    labels = merge_nodes(latents, eps)
    m = labels.max() + 1

    import scipy.sparse as sp

    n = len(labels)
    counts = np.bincount(labels, minlength=m).astype(np.float64)
    member = sp.csr_matrix(
        (np.ones(n, dtype=np.float32), (labels, np.arange(n))), shape=(m, n)
    )
    node_latent = ((member @ latents.astype(np.float32)) / counts[:, None].astype(np.float32)).astype(np.float32)

    src_frames = []
    for off, length in zip(ep_offset, ep_len):
        last_valid = off + length - 1 - frameskip
        if last_valid >= off:
            src_frames.append(np.arange(off, last_valid + 1, stride, dtype=np.int64))
    src_frames = np.concatenate(src_frames)
    dst_frames = src_frames + frameskip

    a_dim = actions.shape[1]
    blocks = np.stack(
        [actions[src_frames + k] for k in range(frameskip)], axis=1
    ).reshape(len(src_frames), frameskip * a_dim)

    graph = MemoryGraph(
        node_of_frame=labels,
        node_latent=node_latent,
        edges_src=labels[src_frames],
        edges_dst=labels[dst_frames],
        edges_action=blocks.astype(np.float32),
        edges_frame=src_frames,
        eps=eps,
    )
    print(f"  graph: {graph.num_nodes} nodes, {len(graph.edges_src)} edges "
          f"({len(graph.edges_src) / max(graph.num_nodes, 1):.1f} edges/node)")
    return graph

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--eps-quantile", type=float, default=None)
    ap.add_argument("--eps", type=float, default=None, help="override auto-tuned eps")
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args()

    cfg = load_env_config(args.env)
    paths = load_paths()
    lat_dir = Path(paths["latents_root"]) / args.env
    latents = np.load(lat_dir / "latents.npy")
    meta = np.load(lat_dir / "meta.npz")

    q = args.eps_quantile if args.eps_quantile is not None else cfg["eps_quantile"]
    eps = args.eps if args.eps is not None else tune_eps(latents, meta["ep_idx"], q)

    graph = build_graph(
        latents, meta["action"], meta["ep_idx"], meta["ep_offset"], meta["ep_len"],
        frameskip=cfg["frameskip"], eps=eps, stride=args.stride,
    )
    out_dir = Path(paths["graphs_root"]) / args.env
    graph.save(out_dir)
    print(f"saved -> {out_dir}")

if __name__ == "__main__":
    main()
