"""Published Qwen3-32B vectors (HF dataset lu-christina/assistant-axis-vectors), CPU."""
import glob, os
import torch

REPO = "lu-christina/assistant-axis-vectors"


def snap():
    g = glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/datasets--{REPO.replace('/', '--')}/snapshots/*/qwen-3-32b"))
    if not g:
        from huggingface_hub import snapshot_download
        snapshot_download(REPO, repo_type="dataset", allow_patterns=["qwen-3-32b/*"])
        return snap()
    return g[0]


def axis(layer=None):
    a = torch.load(f"{snap()}/assistant_axis.pt", map_location="cpu", weights_only=True).float()
    return a if layer is None else a[layer]


def unit_axis(layer):
    a = axis(layer)
    return a / a.norm()


def role(name, layer):
    v = torch.load(f"{snap()}/role_vectors/{name}.pt", map_location="cpu", weights_only=True).float()
    return v[layer] if v.dim() == 2 else v
