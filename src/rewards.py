"""test-time reward interfaces -> per-node reward vector.

Three entry points:
  - goal latent (encoded goal image): distance-based or indicator reward
  - labelled samples {(latent or frame, r)}: k-NN regression onto nodes
  - custom reward families on ground-truth state, averaged per node
"""

import numpy as np

def node_gt_mean(node_of_frame: np.ndarray, gt: np.ndarray, num_nodes: int) -> np.ndarray:
    """Mean ground-truth column per super-node (for reward families & diagnostics)."""
    gt = gt.astype(np.float64)
    if gt.ndim == 1:
        gt = gt[:, None]
    acc = np.zeros((num_nodes, gt.shape[1]))
    np.add.at(acc, node_of_frame, gt)
    counts = np.bincount(node_of_frame, minlength=num_nodes).astype(np.float64)
    return acc / counts[:, None]

def goal_reward(node_latent: np.ndarray, goal_latent: np.ndarray,
                kind: str = "indicator", sigma: float = 1.0,
                indicator_quantile: float = 0.005) -> np.ndarray:
    """Reward from a goal latent.

    kind='indicator': r=1 for nodes within the given distance quantile of the goal.
    kind='gaussian' : r=exp(-d^2 / (2 sigma^2)).
    kind='neg'      : r=-d.
    """
    d = np.linalg.norm(node_latent - goal_latent[None, :], axis=1)
    if kind == "indicator":
        thr = np.quantile(d, indicator_quantile)
        return (d <= thr).astype(np.float64)
    if kind == "gaussian":
        return np.exp(-d**2 / (2 * sigma**2))
    if kind == "neg":
        return -d
    raise ValueError(kind)

def labelled_samples_reward(node_latent: np.ndarray, sample_latents: np.ndarray,
                            sample_rewards: np.ndarray, k: int = 8) -> np.ndarray:
    """Zero-shot standard protocol: spread labelled (z, r) onto nodes by k-NN
    inverse-distance weighting."""
    import faiss

    index = faiss.IndexFlatL2(sample_latents.shape[1])
    index.add(np.ascontiguousarray(sample_latents.astype(np.float32)))
    dist, nbr = index.search(np.ascontiguousarray(node_latent.astype(np.float32)), k)
    w = 1.0 / np.maximum(np.sqrt(np.maximum(dist, 0.0)), 1e-6)
    w /= w.sum(axis=1, keepdims=True)
    return (sample_rewards[nbr] * w).sum(axis=1)

def tworoom_family(node_pos: np.ndarray, node_target: np.ndarray | None = None):
    """Reward family on TwoRoom GT positions.

    Returns dict name -> r(num_nodes,). Positions are env coordinates.
    `goal` / `region` parameters follow the dataset's coordinate scale; tune
    once probing confirms the latent-to-position map.
    """
    fams = {}
    if node_target is not None:
        d = np.linalg.norm(node_pos - node_target, axis=1)
        fams["reach_target"] = (d < 0.1).astype(np.float64)

    def make_reach(goal_xy, tol=0.1):
        d = np.linalg.norm(node_pos - np.asarray(goal_xy)[None], axis=1)
        return (d < tol).astype(np.float64)

    def make_region_penalty(center_xy, radius, weight=1.0):
        d = np.linalg.norm(node_pos - np.asarray(center_xy)[None], axis=1)
        return -weight * (d < radius).astype(np.float64)

    fams["_make_reach"] = make_reach
    fams["_make_region_penalty"] = make_region_penalty
    return fams
