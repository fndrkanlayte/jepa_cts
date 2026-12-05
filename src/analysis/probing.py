"""Linear probing of LeWM latents for ground-truth position.

Validates the ε-defence premise (position is linearly decodable from latents)
and measures the latent scale of physical distances (wall thickness check).

  python -m src.analysis.probing --env tworoom
"""

import argparse
from pathlib import Path

import numpy as np

from ..common import load_paths

PROBE_TARGETS = {
    "tworoom": ["pos_agent", "pos_target"],
    "reacher": ["finger_pos", "target_pos"],
    "pusht": ["state"],
    "cube": ["privileged_block_0_pos", "proprio_effector_pos"],
}

def linear_probe(latents: np.ndarray, target: np.ndarray, ep_idx: np.ndarray,
                 train_frac: float = 0.8, seed: int = 0):
    """Ridge regression latent -> target with an episode-level split.

    Returns (r2_per_dim, rmse_per_dim, W) on held-out episodes.
    """
    rng = np.random.default_rng(seed)
    eps = np.unique(ep_idx)
    rng.shuffle(eps)
    n_train = int(len(eps) * train_frac)
    train_mask = np.isin(ep_idx, eps[:n_train])

    X = latents.astype(np.float64)
    Y = target.astype(np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]

    Xtr, Ytr = X[train_mask], Y[train_mask]
    Xte, Yte = X[~train_mask], Y[~train_mask]

    Xtr_b = np.hstack([Xtr, np.ones((len(Xtr), 1))])
    Xte_b = np.hstack([Xte, np.ones((len(Xte), 1))])
    lam = 1e-3
    A = Xtr_b.T @ Xtr_b + lam * np.eye(Xtr_b.shape[1])
    W = np.linalg.solve(A, Xtr_b.T @ Ytr)

    pred = Xte_b @ W
    ss_res = ((Yte - pred) ** 2).sum(axis=0)
    ss_tot = ((Yte - Yte.mean(axis=0)) ** 2).sum(axis=0)
    r2 = 1.0 - ss_res / ss_tot
    rmse = np.sqrt(((Yte - pred) ** 2).mean(axis=0))
    return r2, rmse, W

def latent_scale_of_distance(latents: np.ndarray, pos: np.ndarray,
                             sample: int = 5000, seed: int = 0):
    """Empirical map: latent L2 distance distribution conditioned on physical
    distance bins — used to pick ε below the wall scale."""
    rng = np.random.default_rng(seed)
    i = rng.choice(len(latents), sample)
    j = rng.choice(len(latents), sample)
    d_lat = np.linalg.norm(latents[i] - latents[j], axis=1)
    d_phy = np.linalg.norm(pos[i] - pos[j], axis=1)
    bins = np.quantile(d_phy, np.linspace(0, 1, 11))
    print("  physical-dist bin -> latent-dist (median):")
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (d_phy >= lo) & (d_phy < hi)
        if m.sum() > 10:
            print(f"    phy [{lo:.3f},{hi:.3f})  lat median {np.median(d_lat[m]):.3f}")
    return d_lat, d_phy

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="tworoom")
    args = ap.parse_args()

    paths = load_paths()
    lat_dir = Path(paths["latents_root"]) / args.env
    latents = np.load(lat_dir / "latents.npy")
    meta = np.load(lat_dir / "meta.npz")
    print(f"[{args.env}] {len(latents)} latents")

    base_env = args.env.split("_")[0]
    for col in PROBE_TARGETS.get(base_env, []):
        if col not in meta:
            continue
        r2, rmse, _ = linear_probe(latents, meta[col], meta["ep_idx"])
        print(f"probe {col:24s} R2 per dim: {np.round(r2, 4)}  RMSE: {np.round(rmse, 4)}")

    if base_env == "tworoom":
        latent_scale_of_distance(latents, meta["pos_agent"])

if __name__ == "__main__":
    main()
