"""Compile-time predictor edge audit (the single-step grounding gate).

For every recorded edge u -> v with action block a_e, compare the frozen
predictor's one-step forecast from the source centroid against the recorded
destination centroid: ||pred(c(u), a_e) - c(v)||. The residual distribution,
read against the merge radius eps, tells whether each recorded transition is
one-step realizable by the frozen model before any task is solved. The
predictor is queried one step per edge and is never composed with itself.

The predictor is invoked exactly as in GraphSolver._first_edge_by_lookahead:
edge action blocks are (optionally) mapped to the policy action space, encoded
by model.action_encoder, then model.predict advances one step. If the model was
trained with a history-stacking convention, mirror it here before use.
"""

from __future__ import annotations

import numpy as np
import torch

from ..graph import MemoryGraph

@torch.inference_mode()
def edge_residuals(
    model,
    graph: MemoryGraph,
    action_scaler=None,
    device: str = "cpu",
    batch_size: int = 4096,
) -> np.ndarray:
    model = model.to(device).eval()
    c = graph.node_latent.astype(np.float32)
    src, dst = graph.edges_src, graph.edges_dst

    acts = graph.edges_action.astype(np.float32)
    if action_scaler is not None:
        e, d = acts.shape
        a_dim = action_scaler.mean_.shape[0]
        acts = action_scaler.transform(
            acts.reshape(e * (d // a_dim), a_dim)
        ).reshape(e, d).astype(np.float32)

    resid = np.empty(len(src), dtype=np.float32)
    for i in range(0, len(src), batch_size):
        sl = slice(i, i + batch_size)
        emb = torch.from_numpy(c[src[sl]]).to(device)
        a = torch.from_numpy(acts[sl]).to(device)
        act_emb = model.action_encoder(a.unsqueeze(1))
        z_next = model.predict(emb.unsqueeze(1), act_emb)[:, 0].cpu().numpy()
        resid[sl] = np.linalg.norm(z_next - c[dst[sl]], axis=1)
    return resid

def summarize(resid: np.ndarray, eps: float) -> dict:
    q = np.quantile(resid, [0.5, 0.9, 0.95, 0.99])
    return {
        "eps": float(eps),
        "n_edges": int(len(resid)),
        "median": float(q[0]),
        "p90": float(q[1]),
        "p95": float(q[2]),
        "p99": float(q[3]),
        "ratio_p90_eps": float(q[1] / eps),
        "frac_gt_eps": float((resid > eps).mean()),
        "frac_gt_2eps": float((resid > 2.0 * eps).mean()),
    }
