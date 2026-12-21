"""Shared utilities: DRIVE loading, image degradation models, GPU helpers."""
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "DRIVE"
RESULTS = ROOT / "results"
FIGS = ROOT / "paper" / "figures"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TRAIN_IDS = list(range(21, 41))
TEST_IDS = list(range(1, 21))
UNET_TRAIN_IDS = list(range(21, 37))
UNET_VAL_IDS = list(range(37, 41))

# Degradation sweeps used throughout the study. Level 0 of each sweep is the reference.
SWEEPS = {
    "contrast": [1.0, 0.7, 0.5, 0.35, 0.25, 0.15, 0.1],
    "contrast_q": [1.0, 0.7, 0.5, 0.35, 0.25, 0.15, 0.1],
    "illumination": [0.0, 0.25, 0.5, 0.75, 0.9],
    "blur": [0.0, 0.75, 1.25, 1.75, 2.5],
    "noise": [0.0, 5.0, 10.0, 15.0, 20.0],
}
NOISE_FLOOR = 2.0  # sensor noise (grey levels) added in the contrast sweep


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_mask(path):
    a = np.array(Image.open(path))
    return a > a.max() / 2


def load_case(idx):
    """Return dict with rgb (3,H,W) float in [0,255], fov, gt1, gt2 (bool HxW numpy)."""
    split = "test" if idx <= 20 else "training"
    d = DATA / split
    rgb = np.array(Image.open(d / "images" / f"{idx:02d}_{split}.tif")).astype(np.float32)
    fov = read_mask(d / "mask" / f"{idx:02d}_{split}_mask.gif")
    gt1 = read_mask(d / "1st_manual" / f"{idx:02d}_manual1.gif")
    gt2 = None
    p2 = d / "2nd_manual" / f"{idx:02d}_manual2.gif"
    if p2.exists():
        gt2 = read_mask(p2)
    return {"id": idx, "rgb": rgb.transpose(2, 0, 1), "fov": fov, "gt": gt1, "gt2": gt2}


def load_split(ids):
    return [load_case(i) for i in ids]


def to_t(x, dtype=torch.float32):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=dtype, device=DEVICE)


def gaussian_kernel1d(sigma, radius=None):
    radius = radius if radius is not None else max(1, int(math.ceil(3 * sigma)))
    x = torch.arange(-radius, radius + 1, device=DEVICE, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def gaussian_blur(x, sigma):
    """Separable Gaussian blur of a (N,C,H,W) tensor with reflect padding."""
    if sigma <= 0:
        return x
    k = gaussian_kernel1d(sigma)
    r = k.numel() // 2
    c = x.shape[1]
    kx = k.view(1, 1, 1, -1).repeat(c, 1, 1, 1)
    ky = k.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), kx, groups=c)
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), ky, groups=c)
    return x


def illumination_field(h, w, beta, device=DEVICE):
    """Smooth multiplicative shading: linear gradient plus radial vignetting, in [1-beta, 1]."""
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=device),
                            torch.linspace(-1, 1, w, device=device), indexing="ij")
    g = 0.5 * (xx + 1) / 2 + 0.5 * (xx ** 2 + yy ** 2) / 2
    g = (g - g.min()) / (g.max() - g.min())
    return 1.0 - beta * g


def degrade(rgb, fov, kind, level, seed=0):
    """Apply a photometric degradation to an RGB image tensor (3,H,W) in [0,255].

    The output is re-quantised to 8 bits, as a real camera/JPEG pipeline would do,
    so that contrast loss also implies loss of grey-level resolution.
    """
    g = torch.Generator(device=rgb.device).manual_seed(seed)
    x = rgb.clone()
    m = fov.float()
    if kind in ("contrast", "contrast_q"):
        mu = (x * m).sum((1, 2), keepdim=True) / m.sum()
        x = mu + level * (x - mu)
        if kind == "contrast":
            x = x + NOISE_FLOOR * torch.randn(x.shape, generator=g, device=x.device)
    elif kind == "illumination":
        x = x * illumination_field(x.shape[1], x.shape[2], level, x.device)
    elif kind == "blur":
        x = gaussian_blur(x[None], level)[0]
    elif kind == "noise":
        x = x + level * torch.randn(x.shape, generator=g, device=x.device)
    else:
        raise ValueError(kind)
    x = torch.round(x.clamp(0, 255))
    return torch.where(fov.bool()[None], x, rgb)


def ensure_dirs():
    for p in [RESULTS, FIGS, RESULTS / "models", RESULTS / "preds"]:
        os.makedirs(p, exist_ok=True)
