"""closed-loop policy as a stable_worldmodel Solver.

GraphSolver plugs into swm.policy.WorldModelPolicy in place of CEMSolver:
encode current obs + goal -> per-goal VI on the memory graph (cached) ->
k-NN node lookup -> greedy best-edge walk for `horizon` action blocks.

Actions are returned in the policy's NORMALIZED action space (the policy
applies process['action'].inverse_transform before stepping), so the solver
takes the fitted action scaler and normalizes the raw edge action blocks.

Plans by pure graph walking by default (no predictor refinement). The optional
one-step predictor lookahead is gated behind `lookahead`; if the model was
trained with a history-stacking convention, mirror it before enabling.
"""

from pathlib import Path
from typing import Any

import numpy as np
import torch

from .graph import MemoryGraph
from .solvers import EdgeIndex, sparse_vi

class GraphSolver:
    """Zero-training planning on the empirical MDP graph (Solver protocol)."""

    def __init__(
        self,
        model,
        graph_dir: str | Path,
        gamma: float = 0.97,
        knn_k: int = 10,
        goal_indicator_eps_scale: float = 1.0,
        vi_tol: float = 1e-6,
        vi_max_iter: int = 2000,
        action_scaler=None,
        device: str = "cpu",
        seed: int = 0,
        lookahead: bool = False,
        n_candidates: int = 64,
    ) -> None:
        import faiss

        self.model = model.to(device).eval()
        self.device = device
        self.gamma = gamma
        self.knn_k = knn_k
        self.goal_scale = goal_indicator_eps_scale
        self.vi_tol = vi_tol
        self.vi_max_iter = vi_max_iter
        self.rng = np.random.default_rng(seed)
        self.lookahead = lookahead
        self.n_candidates = n_candidates

        graph_path = Path(graph_dir)
        if graph_path.suffix == ".npz":
            import numpy as _np

            z = _np.load(graph_path)
            self.graph = MemoryGraph(
                node_of_frame=z["node_of_frame"], node_latent=z["node_latent"],
                edges_src=z["edges_src"], edges_dst=z["edges_dst"],
                edges_action=z["edges_action"], edges_frame=z["edges_frame"],
                eps=float(z["eps"]),
            )
        else:
            self.graph = MemoryGraph.load(graph_path)
        g = self.graph
        self.edge_index = EdgeIndex(g.num_nodes, g.edges_src, g.edges_dst)
        self.index = faiss.IndexFlatL2(g.node_latent.shape[1])
        self.index.add(np.ascontiguousarray(g.node_latent))

        self.edge_action_norm = g.edges_action.copy()
        if action_scaler is not None:
            e, d = g.edges_action.shape
            a_dim = action_scaler.mean_.shape[0]
            raw = g.edges_action.reshape(e * (d // a_dim), a_dim)
            self.edge_action_norm = action_scaler.transform(raw).reshape(e, d).astype(np.float32)

        self._value_cache: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}
        self._fixed: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._fixed_list: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None

    def set_per_env_fixed(self, fixed_list) -> None:
        """Per-env reward mode: fixed_list[b] = (V, best_edge, r) for env b."""
        self._fixed_list = fixed_list

    def set_node_reward(self, r_nodes: np.ndarray) -> None:
        """Solve VI for an arbitrary per-node reward vector (zero-shot
        labelled-samples / programmatic interface). Non-terminal reward."""
        V, best_edge = sparse_vi(
            self.graph.num_nodes, self.graph.edges_src, self.graph.edges_dst,
            r_nodes.astype(np.float64), self.gamma, tol=self.vi_tol,
            max_iter=self.vi_max_iter, edge_index=self.edge_index, verbose=False,
        )
        self._fixed = (V, best_edge, r_nodes.astype(np.float64))

    def configure(self, *, action_space, n_envs: int, config: Any) -> None:
        self._action_space = action_space
        self._n_envs = n_envs
        self._config = config
        self._raw_action_dim = int(np.prod(action_space.shape[1:]))

    @property
    def n_envs(self) -> int:
        return self._n_envs

    @property
    def action_dim(self) -> int:
        return self._raw_action_dim * self._config.action_block

    @property
    def horizon(self) -> int:
        return self._config.horizon

    def __call__(self, *args, **kwargs):
        return self.solve(*args, **kwargs)

    @torch.inference_mode()
    def _encode_frames(self, frames: torch.Tensor) -> np.ndarray:
        """(B, C, H, W) preprocessed pixels -> (B, 192) latents."""
        out = self.model.encode({"pixels": frames.to(self.device).unsqueeze(1)})
        return out["emb"][:, 0].cpu().numpy().astype(np.float32)

    def _value_for_goal(self, z_goal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = z_goal.round(4).tobytes()
        if key not in self._value_cache:
            d = np.linalg.norm(self.graph.node_latent - z_goal[None], axis=1)
            thr = max(self.graph.eps * self.goal_scale, float(d.min()) + 1e-6)
            goal_set = d <= thr
            r = goal_set.astype(np.float64)
            V, best_edge = sparse_vi(
                self.graph.num_nodes, self.graph.edges_src, self.graph.edges_dst,
                r, self.gamma, tol=self.vi_tol, max_iter=self.vi_max_iter,
                terminal_mask=goal_set, edge_index=self.edge_index, verbose=False,
            )
            self._value_cache[key] = (V, best_edge, r)
        return self._value_cache[key]

    def _out_edges(self, node: int) -> np.ndarray:
        """Original edge ids leaving `node` (possibly empty)."""
        ei = self.edge_index
        pos = np.searchsorted(ei.seg_nodes, node)
        if pos >= len(ei.seg_nodes) or ei.seg_nodes[pos] != node:
            return np.empty(0, dtype=np.int64)
        lo = ei.seg_starts[pos]
        hi = ei.seg_starts[pos + 1] if pos + 1 < len(ei.seg_starts) else len(ei.order)
        return ei.order[lo:hi]

    @torch.inference_mode()
    def _first_edge_by_lookahead(self, z: np.ndarray, V: np.ndarray,
                                 goal_set_r: np.ndarray, nbr: np.ndarray) -> int:
        """Candidates = real out-edges of the k nearest nodes; roll the frozen
        predictor one step on the ACTUAL latent; score by r + gamma * V-hat(z')
        with V-hat interpolated over node latents."""
        g = self.graph
        cand = np.concatenate([self._out_edges(int(u)) for u in nbr])
        if len(cand) == 0:
            return -1
        if len(cand) > self.n_candidates:
            cand = self.rng.choice(cand, size=self.n_candidates, replace=False)

        acts = torch.from_numpy(self.edge_action_norm[cand]).to(self.device)
        emb = torch.from_numpy(np.broadcast_to(z, (len(cand), len(z))).copy()).to(self.device)
        act_emb = self.model.action_encoder(acts.unsqueeze(1))
        z_next = self.model.predict(emb.unsqueeze(1), act_emb)[:, 0].cpu().numpy()

        d, vnbr = self.index.search(np.ascontiguousarray(z_next), self.knn_k)
        w = 1.0 / np.maximum(np.sqrt(np.maximum(d, 0.0)), 1e-6)
        w /= w.sum(axis=1, keepdims=True)
        v_hat = (V[vnbr] * w).sum(axis=1)
        r_hat = (goal_set_r[vnbr] * w).sum(axis=1)
        return int(cand[int(np.argmax(r_hat + self.gamma * v_hat))])

    def _plan_from(self, z: np.ndarray, V: np.ndarray, best_edge: np.ndarray,
                   goal_set_r: np.ndarray) -> np.ndarray:
        """First block by predictor lookahead (optional), then best-edge chain.

        Localization is the k-NN restriction of the exact rule (nearest node with
        a finite-valued plan): among the k nearest nodes, take the closest one
        with an outgoing edge; the exact global argmin is recovered as k grows.
        """
        g = self.graph
        _, nbr = self.index.search(z[None], self.knn_k)
        plan = np.zeros((self.horizon, self.edge_action_norm.shape[1]), dtype=np.float32)

        e0 = -1
        if self.lookahead:
            e0 = self._first_edge_by_lookahead(z, V, goal_set_r, nbr[0])
        if e0 < 0:
            for u in nbr[0]:
                if best_edge[u] >= 0:
                    e0 = int(best_edge[u])
                    break
        if e0 < 0:
            return plan

        plan[0] = self.edge_action_norm[e0]
        node = int(g.edges_dst[e0])
        for h in range(1, self.horizon):
            e = best_edge[node]
            if e < 0:
                break
            plan[h] = self.edge_action_norm[e]
            node = int(g.edges_dst[e])
        return plan

    @torch.inference_mode()
    def solve(self, info_dict: dict, init_action: torch.Tensor | None = None) -> dict:
        pixels = info_dict["pixels"]
        B = pixels.shape[0]
        z_now = self._encode_frames(pixels[:, -1])

        actions = np.zeros((B, self.horizon, self.action_dim), dtype=np.float32)
        if self._fixed_list is not None:
            for b in range(B):
                V, best_edge, r = self._fixed_list[b]
                actions[b] = self._plan_from(z_now[b], V, best_edge, r)
        elif self._fixed is not None:
            V, best_edge, r = self._fixed
            for b in range(B):
                actions[b] = self._plan_from(z_now[b], V, best_edge, r)
        else:
            z_goal = self._encode_frames(info_dict["goal"][:, -1])
            for b in range(B):
                V, best_edge, goal_r = self._value_for_goal(z_goal[b])
                actions[b] = self._plan_from(z_now[b], V, best_edge, goal_r)

        return {"actions": torch.from_numpy(actions)}
