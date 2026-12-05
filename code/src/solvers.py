"""Value iteration on the empirical MDP graph."""

import numpy as np


class EdgeIndex:
    """Edges sorted by src with segment boundaries, for fast segment-max VI."""

    def __init__(self, num_nodes: int, edges_src: np.ndarray, edges_dst: np.ndarray):
        self.num_nodes = num_nodes
        self.order = np.argsort(edges_src, kind="stable")
        self.src_sorted = edges_src[self.order]
        self.dst_sorted = edges_dst[self.order]
        self.seg_nodes, seg_starts = np.unique(self.src_sorted, return_index=True)
        self.seg_starts = seg_starts
        self.out_deg = np.zeros(num_nodes, dtype=np.int64)
        np.add.at(self.out_deg, edges_src, 1)


def sparse_vi(num_nodes: int, edges_src: np.ndarray, edges_dst: np.ndarray,
              node_reward: np.ndarray, gamma: float,
              tol: float = 1e-6, max_iter: int = 2000,
              terminal_mask: np.ndarray | None = None,
              edge_index: EdgeIndex | None = None, verbose: bool = True,
              residuals: list | None = None):
    """V(i) = max over out-edges (i -> j) of [ r(j) + gamma * V(j) ].

    Reward is node-based (r(j) on arrival). Terminal nodes (terminal_mask)
    are absorbing. Nodes without out-edges have V = 0. Returns (V, best_edge)
    where best_edge[i] is the argmax edge id of node i (-1 for dangling nodes).

    For the induced greedy deterministic policy, this fixed point equals the
    successor-measure value (I - gamma * P_pi)^{-1} r up to the first-reward
    reindexing r + gamma * V; no matrix inverse is ever formed.
    """
    ei = edge_index or EdgeIndex(num_nodes, edges_src, edges_dst)
    V = np.zeros(num_nodes, dtype=np.float64)
    r_dst_full = node_reward.astype(np.float64)
    dst = ei.dst_sorted
    r_dst = r_dst_full[dst]
    term = terminal_mask[dst] if terminal_mask is not None else None

    for it in range(max_iter):
        q = r_dst + gamma * V[dst]
        if term is not None:
            q = np.where(term, r_dst, q)
        seg_max = np.maximum.reduceat(q, ei.seg_starts)
        V_new = np.zeros(num_nodes)
        V_new[ei.seg_nodes] = seg_max
        delta = np.abs(V_new - V).max()
        V = V_new
        if residuals is not None:
            residuals.append(float(delta))
        if delta < tol:
            break
    else:
        print(f"  [vi] WARNING: no convergence after {max_iter} iters (delta={delta:.2e})")

    q = r_dst + gamma * V[dst]
    if term is not None:
        q = np.where(term, r_dst, q)
    seg_counts = np.diff(np.append(ei.seg_starts, len(q)))
    seg_max = np.maximum.reduceat(q, ei.seg_starts)
    is_max = q >= np.repeat(seg_max, seg_counts) - 1e-12
    pos = np.where(is_max, np.arange(len(q)), len(q))
    argmax_in_seg = np.minimum.reduceat(pos, ei.seg_starts)
    best_edge = np.full(num_nodes, -1, dtype=np.int64)
    best_edge[ei.seg_nodes] = ei.order[argmax_in_seg]
    if verbose:
        print(f"  [vi] converged in {it + 1} iters, V in [{V.min():.3f}, {V.max():.3f}]")
    return V, best_edge
