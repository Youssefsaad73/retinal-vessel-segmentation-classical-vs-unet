"""U-Net (Ronneberger et al., 2015) for DRIVE vessel segmentation, trained on the GPU.

Variants
  standard : RGB input, geometric augmentation + mild photometric jitter.
  robust   : as standard + strong photometric degradation augmentation (contrast reduction,
             uneven illumination, gamma, noise). Blur is deliberately NOT used so that the
             blur sweep is an out-of-distribution test.
  hybrid   : input is the classical enhanced image (green, CLAHE, Wiener), standard augmentation.

Usage: python unet.py --variant standard --seed 0
"""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from classical import DEFAULT_CFG, preprocess
from common import (DEVICE, RESULTS, UNET_TRAIN_IDS, UNET_VAL_IDS, ensure_dirs, illumination_field,
                    load_split, seed_all, to_t)
from metrics import auc_gpu


# ----------------------------------------------------------------------------- model
class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout, p=0.0):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Dropout2d(p) if p > 0 else nn.Identity(),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, cin=3, base=32, depth=4):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.down = nn.ModuleList([DoubleConv(cin, ch[0])] +
                                  [DoubleConv(ch[i], ch[i + 1], 0.1 if i == depth - 1 else 0.0) for i in range(depth)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([DoubleConv(2 * ch[i], ch[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, d in enumerate(self.down):
            x = d(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([skips.pop(), up(x)], 1))
        return self.head(x)


# ----------------------------------------------------------------------------- inputs
# Enhancement used for the hybrid input (fixed: the trained hybrid models depend on it).
HYBRID_PRE = dict(DEFAULT_CFG, gray="green", fov_erode=0, homomorphic=False, clahe=True, clahe_clip=2.0,
                  clahe_grid=16, wiener=True, wiener_k=3)


def classical_cfg():
    return HYBRID_PRE


def make_input(rgb, fov, variant):
    """rgb (3,H,W) in [0,255] on GPU -> network input (C,H,W), z-scored inside the FOV."""
    if variant == "hybrid":
        x = preprocess(rgb, fov, classical_cfg())[0]
    else:
        x = rgb / 255.0
    v = x[:, fov]
    x = (x - v.mean(1)[:, None, None]) / (v.std(1)[:, None, None] + 1e-6)
    return x * fov[None]


def random_photometric(rgb, fov, strong, gen):
    u = lambda a, b: a + (b - a) * torch.rand(1, generator=gen, device=DEVICE).item()
    x = rgb.clone()
    m = fov.float()
    mu = (x * m).sum((1, 2), keepdim=True) / m.sum()
    if not strong:
        x = mu * u(0.9, 1.1) + u(0.85, 1.15) * (x - mu)
        return torch.where(fov[None], x.clamp(0, 255), rgb)
    if u(0, 1) < 0.5:
        x = mu + math.exp(u(math.log(0.1), 0.0)) * (x - mu)
    if u(0, 1) < 0.5:
        f = illumination_field(x.shape[1], x.shape[2], u(0, 0.9))
        if u(0, 1) < 0.5:
            f = f.flip(1)
        if u(0, 1) < 0.5:
            f = f.flip(0)
        x = x * f
    if u(0, 1) < 0.5:
        x = 255 * (x.clamp(0, 255) / 255) ** u(0.7, 1.4)
    if u(0, 1) < 0.5:
        x = x + u(0, 20) * torch.randn(x.shape, generator=gen, device=DEVICE)
    x = torch.round(x.clamp(0, 255))
    return torch.where(fov[None], x, rgb)


def random_geometric(x, y, m, gen):
    """Random rotation, isotropic scale and flips applied jointly to a batch of full images."""
    n = x.shape[0]
    ang = (torch.rand(n, generator=gen, device=DEVICE) * 2 - 1) * math.pi
    sc = 0.9 + 0.2 * torch.rand(n, generator=gen, device=DEVICE)
    fl = torch.where(torch.rand(n, generator=gen, device=DEVICE) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos * fl, -sin, torch.zeros_like(cos)], 1),
                         torch.stack([sin * fl, cos, torch.zeros_like(cos)], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    y = F.grid_sample(y, grid, mode="bilinear", padding_mode="zeros", align_corners=False) > 0.5
    m = F.grid_sample(m, grid, mode="nearest", padding_mode="zeros", align_corners=False) > 0.5
    return x, y.float(), m.float()


def random_crops(x, y, m, size, per_img, gen):
    n, _, h, w = x.shape
    xs, ys, ms = [], [], []
    for i in range(n):
        got = 0
        while got < per_img:
            r = int(torch.randint(0, h - size + 1, (1,), generator=gen, device=DEVICE))
            c = int(torch.randint(0, w - size + 1, (1,), generator=gen, device=DEVICE))
            mm = m[i, :, r:r + size, c:c + size]
            if mm.mean() < 0.3:
                continue
            xs.append(x[i, :, r:r + size, c:c + size]); ys.append(y[i, :, r:r + size, c:c + size]); ms.append(mm)
            got += 1
    return torch.stack(xs), torch.stack(ys), torch.stack(ms)


def loss_fn(logits, y, m):
    bce = (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * m).sum() / m.sum()
    p = torch.sigmoid(logits) * m
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + (y * m).sum() + 1)
    return bce + dice


@torch.no_grad()
def predict(model, inp, tta=True):
    """inp (C,H,W) -> probability map (H,W). Full-image inference with padding to /16."""
    model.eval()
    c, h, w = inp.shape
    H, W = math.ceil(h / 16) * 16, math.ceil(w / 16) * 16
    x = F.pad(inp[None], (0, W - w, 0, H - h))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        p = torch.sigmoid(model(x).float())
        if tta:
            p = p + torch.sigmoid(model(x.flip(-1)).float()).flip(-1)
            p = p / 2
    return p[0, 0, :h, :w].float()


def load_model(variant, seed):
    ck = torch.load(RESULTS / "models" / f"unet_{variant}_s{seed}.pt", map_location=DEVICE)
    model = UNet(cin=1 if variant == "hybrid" else 3).to(DEVICE)
    model.load_state_dict(ck["state"])
    model.eval()
    return model, ck["threshold"]


# ----------------------------------------------------------------------------- training
def train(variant, seed, iters=10000, imgs_per_iter=8, crops_per_img=4, size=128, lr=2e-3):
    ensure_dirs()
    seed_all(seed)
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tr, va = load_split(UNET_TRAIN_IDS), load_split(UNET_VAL_IDS)
    for c in tr + va:
        c["rgb_t"], c["fov_t"], c["gt_t"] = to_t(c["rgb"]), to_t(c["fov"], torch.bool), to_t(c["gt"])
        if variant == "hybrid":
            c["inp_clean"] = make_input(c["rgb_t"], c["fov_t"], variant)
    model = UNet(cin=1 if variant == "hybrid" else 3).to(DEVICE).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=iters, pct_start=0.05)
    log, best, t0 = [], (-1, None), time.time()
    for it in range(1, iters + 1):
        model.train()
        idx = torch.randint(0, len(tr), (imgs_per_iter,), generator=gen, device=DEVICE).tolist()
        xs, ys, ms = [], [], []
        for i in idx:
            c = tr[i]
            if variant == "hybrid":
                x = c["inp_clean"]
                a = 0.85 + 0.3 * torch.rand(1, generator=gen, device=DEVICE).item()
                x = x * a * c["fov_t"][None]
            else:
                x = make_input(random_photometric(c["rgb_t"], c["fov_t"], variant == "robust", gen),
                               c["fov_t"], variant)
            xs.append(x); ys.append(c["gt_t"][None]); ms.append(c["fov_t"].float()[None])
        x, y, m = random_geometric(torch.stack(xs), torch.stack(ys), torch.stack(ms), gen)
        x, y, m = random_crops(x, y, m, size, crops_per_img, gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x.contiguous(memory_format=torch.channels_last)).float()
        loss = loss_fn(logits, y, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step()
        if it % 250 == 0 or it == iters:
            probs = [predict(model, c["inp_clean"] if variant == "hybrid" else make_input(c["rgb_t"], c["fov_t"], variant),
                             tta=False) for c in va]
            auc = np.mean([auc_gpu(p[c["fov_t"]], c["gt_t"][c["fov_t"]].bool())[0] for p, c in zip(probs, va)])
            dices = {t: np.mean([dice_t(p, c, t) for p, c in zip(probs, va)]) for t in np.arange(0.2, 0.91, 0.05)}
            t_best = max(dices, key=dices.get)
            log.append(dict(iter=it, loss=loss.item(), val_auc=auc, val_dice=dices[t_best], thr=t_best,
                            time=time.time() - t0))
            print(f"[{variant} s{seed}] it {it} loss {loss.item():.4f} val AUC {auc:.4f} Dice {dices[t_best]:.4f} "
                  f"@{t_best:.2f} ({time.time() - t0:.0f}s)", flush=True)
            if dices[t_best] > best[0] and it >= iters // 4:
                best = (dices[t_best], float(t_best))
                torch.save(dict(state=model.state_dict(), threshold=float(t_best), iter=it),
                           RESULTS / "models" / f"unet_{variant}_s{seed}.pt")
    meta = dict(variant=variant, seed=seed, best_val_dice=best[0], threshold=best[1], train_time_s=time.time() - t0,
                params=sum(p.numel() for p in model.parameters()), log=log)
    json.dump(meta, open(RESULTS / "models" / f"unet_{variant}_s{seed}.json", "w"), indent=1)


def dice_t(p, c, t):
    f = c["fov_t"]
    pr, g = (p > t)[f], c["gt_t"][f].bool()
    return (2 * (pr & g).sum() / (pr.sum() + g.sum())).item()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="standard", choices=["standard", "robust", "hybrid"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=10000)
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    train(a.variant, a.seed, a.iters)
