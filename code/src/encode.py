"""encode an offline dataset with the frozen LeWM encoder, cache latents.

Output layout (DATA_ROOT/latents/<env>/):
  latents.npy   (N, 192) float32  — per-frame CLS->projector embedding
  meta.npz      ep_idx, step_idx, ep_offset, ep_len, action (N, a_dim) + env GT columns

Transitions are NOT materialized here; graph.py derives edges (t -> t+frameskip)
within episodes, with the 10-dim action block action[t:t+frameskip].reshape(-1).

Usage:
  python -m src.encode --env tworoom [--episodes 2000] [--batch 64] [--device cpu]
"""

import argparse
import time
from pathlib import Path

import numpy as np

from .common import load_lewm, load_paths, open_dataset, preprocess_pixels

GT_COLUMNS = {
    "tworoom": ["pos_agent", "pos_target", "observation", "reward", "distance_to_target"],
    "reacher": ["qpos", "qvel", "finger_pos", "target_pos", "observation", "reward", "success"],
    "pusht": ["state", "proprio"],
    "cube": [
        "qpos", "qvel", "privileged_block_0_pos", "privileged_block_0_quat",
        "proprio_effector_pos", "reward", "success",
    ],
}

def encode_env(env: str, episodes: int | None = None, batch: int = 64, device: str = "cpu") -> Path:
    import torch

    paths = load_paths()
    out_dir = Path(paths["latents_root"]) / env
    out_dir.mkdir(parents=True, exist_ok=True)

    model = load_lewm(env, device=device)
    torch.set_grad_enabled(False)

    with open_dataset(env) as f:
        ep_offset, ep_len = f["ep_offset"][:], f["ep_len"][:]
        if episodes is not None:
            ep_offset, ep_len = ep_offset[:episodes], ep_len[:episodes]
        n_frames = int(ep_offset[-1] + ep_len[-1])

        pixels = f["pixels"]
        latents = np.empty((n_frames, 192), dtype=np.float32)

        t0 = time.time()
        for start in range(0, n_frames, batch):
            stop = min(start + batch, n_frames)
            x = preprocess_pixels(pixels[start:stop]).to(device)
            out = model.encode({"pixels": x.unsqueeze(1)})
            latents[start:stop] = out["emb"][:, 0].cpu().numpy()
            if start % (batch * 50) == 0:
                fps = stop / max(time.time() - t0, 1e-9)
                eta_min = (n_frames - stop) / max(fps, 1e-9) / 60
                print(f"  [{env}] {stop}/{n_frames} frames  {fps:.1f} fps  ETA {eta_min:.0f} min", flush=True)

        np.save(out_dir / "latents.npy", latents)

        meta = {
            "ep_offset": ep_offset,
            "ep_len": ep_len,
            "action": f["action"][:n_frames].astype(np.float32),
        }
        ep_col = "ep_idx" if "ep_idx" in f else "episode_idx"
        meta["ep_idx"] = f[ep_col][:n_frames]
        meta["step_idx"] = f["step_idx"][:n_frames]
        for col in GT_COLUMNS.get(env, []):
            if col in f:
                arr = f[col][:n_frames]
                if arr.dtype == object:
                    continue
                meta[col] = arr
        np.savez(out_dir / "meta.npz", **meta)

    print(f"[{env}] cached {n_frames} latents -> {out_dir}  ({time.time() - t0:.0f}s)")
    return out_dir

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True, choices=list(GT_COLUMNS))
    ap.add_argument("--episodes", type=int, default=None, help="limit to first N episodes")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    encode_env(args.env, episodes=args.episodes, batch=args.batch, device=args.device)

if __name__ == "__main__":
    main()
