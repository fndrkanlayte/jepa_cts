"""TwoRoom closed-loop evaluation: JEPA-CTS GraphSolver under the exact le-wm protocol.

Mirrors le-wm eval.py (config/eval/tworoom.yaml) with the CEM solver
replaced by src.act.GraphSolver. Same dataset-driven start/goal sampling,
same callables, same budget.

  python scripts/eval_tworoom.py [--num-eval 50] [--seed 42] [--video]
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import stable_pretraining as spt
import stable_worldmodel as swm
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms

from src.act import GraphSolver
from src.common import load_env_config, load_lewm, load_paths

IMG_TRANSFORM = transforms.Compose([
    transforms.ToImage(),
    transforms.ToDtype(torch.float32, scale=True),
    transforms.Normalize(**spt.data.dataset_stats.ImageNet),
    transforms.Resize(size=224),
])

CALLABLES = [
    {"method": "_set_state", "args": {"state": {"value": "proprio"}}},
    {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_proprio"}}},
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-eval", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--gamma", type=float, default=None)
    ap.add_argument("--receding", type=int, default=5,
                    help="action blocks per replan; 5 = official protocol "
                         "(also empirically best: committed graph paths beat "
                         "per-block replanning churn, 100% vs 90% on TwoRoom)")
    ap.add_argument("--graph", default=None,
                    help="explicit graph dir or .npz (overrides default slot)")
    args = ap.parse_args()

    cfg = load_env_config("tworoom")
    paths = load_paths()
    ev = cfg["eval"]
    goal_offset, eval_budget = ev["goal_offset_steps"], ev["eval_budget"]

    dataset = swm.data.HDF5Dataset(
        "tworoom", keys_to_cache=["action", "proprio"], cache_dir=paths["data_root"],
    )

    process = {}
    for col in ["action", "proprio"]:
        scaler = preprocessing.StandardScaler()
        col_data = dataset.get_col_data(col)
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        scaler.fit(col_data)
        process[col] = scaler
        if col != "action":
            process[f"goal_{col}"] = scaler

    world = swm.World(
        env_name="swm/TwoRoom-v1",
        num_envs=args.num_eval,
        image_shape=(224, 224),
        max_episode_steps=2 * eval_budget,
    )

    model = load_lewm("tworoom")
    default_graph = Path(paths["graphs_root"]) / "tworoom"
    solver = GraphSolver(
        model=model,
        graph_dir=Path(args.graph) if args.graph else default_graph,
        gamma=args.gamma if args.gamma is not None else cfg["gamma"],
        knn_k=cfg["knn_k"],
        vi_tol=cfg["vi_tol"],
        vi_max_iter=cfg["vi_max_iter"],
        action_scaler=process["action"],
    )
    plan_config = swm.PlanConfig(horizon=5, receding_horizon=args.receding, action_block=5)
    policy = swm.policy.WorldModelPolicy(
        solver=solver, config=plan_config, process=process,
        transform={"pixels": IMG_TRANSFORM, "goal": IMG_TRANSFORM},
    )

    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_indices = np.unique(dataset.get_col_data(col_name))
    step_idx_col = dataset.get_col_data("step_idx")
    ep_idx_col = dataset.get_col_data(col_name)
    episode_len = np.array([
        step_idx_col[ep_idx_col == ep].max() + 1 for ep in ep_indices
    ])
    max_start = {ep: episode_len[i] - goal_offset - 1 for i, ep in enumerate(ep_indices)}
    max_start_per_row = np.array([max_start[ep] for ep in ep_idx_col])
    valid_indices = np.nonzero(step_idx_col <= max_start_per_row)[0]
    print(f"{len(valid_indices)} valid starting points")

    g = np.random.default_rng(args.seed)
    rows = np.sort(valid_indices[g.choice(len(valid_indices) - 1, size=args.num_eval, replace=False)])
    eval_episodes = dataset.get_row_data(rows)[col_name]
    eval_start_idx = dataset.get_row_data(rows)["step_idx"]

    world.set_policy(policy)
    out_dir = Path(__file__).parent / "eval_out"
    out_dir.mkdir(exist_ok=True)

    t0 = time.time()
    metrics = world.evaluate(
        dataset=dataset,
        start_steps=eval_start_idx.tolist(),
        goal_offset=goal_offset,
        eval_budget=eval_budget,
        episodes_idx=eval_episodes.tolist(),
        callables=CALLABLES,
        video=out_dir if args.video else None,
    )
    dt = time.time() - t0
    print("metrics:", metrics)
    print(f"eval time: {dt:.0f}s")

    with open(out_dir / "tworoom_results.txt", "a", encoding="utf-8") as f:
        f.write(f"\nseed={args.seed} num_eval={args.num_eval} gamma={solver.gamma} "
                f"latent={args.latent} receding={args.receding} "
                f"graph={args.graph or default_graph}\n{metrics}\ntime={dt:.0f}s\n")

if __name__ == "__main__":
    main()
