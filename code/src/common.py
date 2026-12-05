"""Shared utilities: path registry, dataset access, LeWM loading."""

from pathlib import Path

import h5py
import hdf5plugin
import numpy as np
import yaml

PKG_ROOT = Path(__file__).resolve().parents[1]

def load_paths() -> dict:
    with open(PKG_ROOT / "configs" / "paths.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)

def load_env_config(env: str) -> dict:
    with open(PKG_ROOT / "configs" / f"{env}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)

_VIT_RENAMES = [
    (".attention.attention.query.", ".attention.q_proj."),
    (".attention.attention.key.", ".attention.k_proj."),
    (".attention.attention.value.", ".attention.v_proj."),
    (".attention.output.dense.", ".attention.o_proj."),
    (".intermediate.dense.", ".mlp.fc1."),
    (".output.dense.", ".mlp.fc2."),
]

def _remap_vit_keys(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        if k.startswith("encoder.encoder.layer."):
            k = k.replace("encoder.encoder.layer.", "encoder.layers.", 1)
            for old, new in _VIT_RENAMES:
                if old in k:
                    k = k.replace(old, new, 1)
                    break
        out[k] = v
    return out

def load_lewm(env: str, device: str = "cpu"):
    """Load the frozen LeWM checkpoint for an env. Returns model in eval mode."""
    import json

    import torch
    from hydra.utils import instantiate

    paths = load_paths()
    folder = Path(paths["checkpoints"][env])
    config = json.loads((folder / "config.json").read_text())
    state_dict = torch.load(folder / "weights.pt", map_location="cpu")
    model = instantiate(config)
    try:
        model.load_state_dict(state_dict)
    except RuntimeError:
        model.load_state_dict(_remap_vit_keys(state_dict))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device)

def open_dataset(env: str) -> h5py.File:
    paths = load_paths()
    return h5py.File(paths["datasets"][env], "r")

def episode_table(f: h5py.File) -> tuple[np.ndarray, np.ndarray]:
    """Return (ep_offset, ep_len) arrays defining episode boundaries."""
    return f["ep_offset"][:], f["ep_len"][:]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def preprocess_pixels(pixels_uint8: np.ndarray):
    """uint8 (B, H, W, C) -> float32 normalized (B, C, H, W) torch tensor.

    Matches le-wm eval.py: ToImage -> ToDtype(scale=True) -> Normalize(ImageNet).
    Input is already 224x224 so no resize.
    """
    import torch

    x = pixels_uint8.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    x = np.ascontiguousarray(x.transpose(0, 3, 1, 2))
    return torch.from_numpy(x)
