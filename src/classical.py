"""Classical (non-learned) retinal vessel segmentation, implemented on the GPU with PyTorch.

Pipeline: channel selection -> FOV extension -> homomorphic illumination correction
(frequency domain) -> CLAHE -> adaptive Wiener denoising -> vessel enhancement filters
(matched filter, morphological top-hat, isotropic undecimated wavelet, Hessian/Frangi)
-> z-score fusion -> thresholding (Otsu or hysteresis via morphological reconstruction)
-> small-component removal.
"""
import math

import kornia
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from skimage.filters import threshold_otsu

from common import DEVICE, gaussian_blur

DEFAULT_CFG = dict(
    gray="green",
    fov_erode=0, fov_iters=60,
    homomorphic=True, homo_period=40.0, homo_gl=0.6, homo_gh=1.6,
    clahe=True, clahe_clip=2.0, clahe_grid=8,
    wiener=True, wiener_k=3,
    mf_sigmas=(1.0, 1.5, 2.0), mf_lengths=(7, 9, 11), n_orient=12,
    morph_line=11, morph_disk=6,
    iuwt_levels=(2, 3),
    frangi_sigmas=(1.0, 1.5, 2.0, 3.0), frangi_beta=0.5,
    fuse=("mf", "tophat", "iuwt", "frangi"),
    thr_mode="hysteresis", thr=1.6, thr_low=0.9, min_size=30,
)


# ----------------------------------------------------------------------------- preprocessing
def to_gray(rgb, fov, mode="green"):
    """rgb: (3,H,W) in [0,255]. Returns (1,1,H,W) in [0,1]."""
    x = rgb / 255.0
    if mode == "green":
        g = x[1]
    elif mode == "luminance":
        g = 0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]
    elif mode == "pca":
        # First principal component of the RGB pixel distribution inside the FOV.
        v = x[:, fov].T
        v = v - v.mean(0)
        _, _, vh = torch.linalg.svd(v, full_matrices=False)
        w = vh[0]
        w = w * torch.sign(w[1])  # orient so the green contribution is positive
        g = torch.einsum("c,chw->hw", w / w.abs().sum(), x)
    else:
        raise ValueError(mode)
    return g[None, None]


def fov_extend(img, fov, iters=60):
    """Iteratively grow the image outside the FOV with the local mean of FOV pixels
    so that filters do not respond to the strong FOV border (Soares et al., 2006)."""
    m = fov.float()[None, None]
    x = img * m
    k = torch.ones(1, 1, 3, 3, device=img.device)
    for _ in range(iters):
        s = F.conv2d(x, k, padding=1)
        c = F.conv2d(m, k, padding=1)
        ring = (c > 0) & (m == 0)
        x = torch.where(ring, s / c.clamp(min=1), x)
        m = torch.where(ring, torch.ones_like(m), m)
    return torch.where(m > 0, x, x[m > 0].mean())


def robust_rescale(x, fov, lo=0.5, hi=99.5):
    v = x[0, 0][fov]
    a, b = torch.quantile(v, lo / 100), torch.quantile(v, hi / 100)
    return ((x - a) / (b - a + 1e-8)).clamp(0, 1)


def homomorphic(img, fov, period=40.0, gl=0.6, gh=1.6):
    """Homomorphic filtering in the 2-D DFT domain: log -> Gaussian high-emphasis filter -> exp.
    Attenuates the slowly varying illumination term, boosts reflectance detail."""
    _, _, h, w = img.shape
    p = int(period)
    z = torch.log(img + 1e-3)
    z = F.pad(z, (p, p, p, p), mode="reflect")
    H, W = z.shape[-2:]
    fy = torch.fft.fftfreq(H, device=img.device)[:, None]
    fx = torch.fft.fftfreq(W, device=img.device)[None, :]
    d2 = fx ** 2 + fy ** 2
    d0 = 1.0 / period
    filt = (gh - gl) * (1 - torch.exp(-d2 / (2 * d0 ** 2))) + gl
    out = torch.fft.ifft2(torch.fft.fft2(z) * filt).real
    out = torch.exp(out[..., p:p + h, p:p + w])
    return robust_rescale(out, fov)


def clahe(img, clip=2.0, grid=8):
    return kornia.enhance.equalize_clahe(img.clamp(0, 1), clip_limit=float(clip), grid_size=(grid, grid))


def box_mean(x, k):
    return F.avg_pool2d(F.pad(x, (k // 2,) * 4, mode="reflect"), k, stride=1)


def adaptive_wiener(img, k=3):
    """Locally adaptive Wiener filter (Lim, 1990; MATLAB wiener2). Noise power is the mean local variance."""
    mu = box_mean(img, k)
    var = (box_mean(img ** 2, k) - mu ** 2).clamp(min=0)
    noise = var.mean()
    gain = (var - noise).clamp(min=0) / var.clamp(min=noise)
    return mu + gain * (img - mu)


def preprocess(rgb, fov, cfg=None):
    """Return the enhanced grey image (vessels dark) on the extended FOV, (1,1,H,W) in [0,1]."""
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    g = to_gray(rgb, fov, cfg["gray"])
    inner = fov
    if cfg["fov_erode"] > 0:
        r = int(cfg["fov_erode"])
        inner = -F.max_pool2d(-fov.float()[None, None], 2 * r + 1, 1, r)[0, 0] > 0.5
    g = fov_extend(g, inner, cfg["fov_iters"])
    if cfg["homomorphic"]:
        g = homomorphic(g, fov, cfg["homo_period"], cfg["homo_gl"], cfg["homo_gh"])
    else:
        g = robust_rescale(g, fov)
    if cfg["clahe"]:
        g = clahe(g, cfg["clahe_clip"], cfg["clahe_grid"])
    if cfg["wiener"]:
        g = adaptive_wiener(g, cfg["wiener_k"])
    return g


# ----------------------------------------------------------------------------- vessel filters
def matched_filter_bank(sigma, length, n_orient=12):
    """Chaudhuri et al. (1989) Gaussian-profile matched filter kernels, zero-mean, unit L2 norm."""
    r = int(math.ceil(max(3 * sigma, length / 2))) + 1
    yy, xx = torch.meshgrid(torch.arange(-r, r + 1, device=DEVICE, dtype=torch.float32),
                            torch.arange(-r, r + 1, device=DEVICE, dtype=torch.float32), indexing="ij")
    ks = []
    for i in range(n_orient):
        t = math.pi * i / n_orient
        u = xx * math.cos(t) + yy * math.sin(t)       # across the vessel
        v = -xx * math.sin(t) + yy * math.cos(t)      # along the vessel
        sup = (u.abs() <= 3 * sigma) & (v.abs() <= length / 2)
        k = torch.exp(-u ** 2 / (2 * sigma ** 2)) * sup
        k = torch.where(sup, k - k[sup].mean(), torch.zeros_like(k))
        ks.append(k / k.norm())
    return torch.stack(ks)[:, None]


def matched_filter(v, sigmas, lengths, n_orient=12):
    """2-D cross-correlation with the oriented kernel bank; max over orientation and scale."""
    out = None
    for s, L in zip(sigmas, lengths):
        k = matched_filter_bank(s, L, n_orient)
        r = k.shape[-1] // 2
        resp = F.conv2d(F.pad(v, (r,) * 4, mode="reflect"), k).amax(1, keepdim=True)
        out = resp if out is None else torch.maximum(out, resp)
    return out


def _shift_reduce(x, offsets, op):
    r = max(max(abs(dy), abs(dx)) for dy, dx in offsets)
    xp = F.pad(x, (r,) * 4, mode="replicate")
    h, w = x.shape[-2:]
    out = None
    for dy, dx in offsets:
        s = xp[..., r + dy:r + dy + h, r + dx:r + dx + w]
        out = s if out is None else (torch.minimum(out, s) if op == "min" else torch.maximum(out, s))
    return out


def line_offsets(length, theta):
    h = length // 2
    pts = {(int(round(t * math.sin(theta))), int(round(t * math.cos(theta)))) for t in range(-h, h + 1)}
    return sorted(pts)


def disk_offsets(r):
    return [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1) if dy * dy + dx * dx <= r * r]


def opening(x, offsets):
    neg = [(-dy, -dx) for dy, dx in offsets]
    return _shift_reduce(_shift_reduce(x, offsets, "min"), neg, "max")


def tophat_response(v, line_len=11, disk_r=6, n_orient=12):
    """Supremum of oriented linear openings (keeps elongated structures, removes noise),
    followed by a white top-hat with a disk wider than the largest vessel."""
    s = None
    for i in range(n_orient):
        o = opening(v, line_offsets(line_len, math.pi * i / n_orient))
        s = o if s is None else torch.maximum(s, o)
    return s - opening(s, disk_offsets(disk_r))


def iuwt(v, levels=(2, 3)):
    """Isotropic undecimated (a trous) B3-spline wavelet transform; returns the sum of the
    selected detail planes (Bankhead et al., 2012)."""
    h = torch.tensor([1, 4, 6, 4, 1], device=v.device, dtype=torch.float32) / 16
    c_prev, out = v, torch.zeros_like(v)
    for j in range(1, max(levels) + 1):
        step = 2 ** (j - 1)
        k = torch.zeros(4 * step + 1, device=v.device)
        k[::step] = h
        r = k.numel() // 2
        c = F.conv2d(F.pad(c_prev, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
        c = F.conv2d(F.pad(c, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
        if j in levels:
            out = out + (c_prev - c)
        c_prev = c
    return out


def hessian(x, sigma):
    g = gaussian_blur(x, sigma)
    gp = F.pad(g, (1, 1, 1, 1), mode="replicate")
    c = gp[..., 1:-1, 1:-1]
    dxx = gp[..., 1:-1, 2:] - 2 * c + gp[..., 1:-1, :-2]
    dyy = gp[..., 2:, 1:-1] - 2 * c + gp[..., :-2, 1:-1]
    dxy = (gp[..., 2:, 2:] - gp[..., 2:, :-2] - gp[..., :-2, 2:] + gp[..., :-2, :-2]) / 4
    return dxx * sigma ** 2, dyy * sigma ** 2, dxy * sigma ** 2


def frangi(v, sigmas=(1.0, 1.5, 2.0, 3.0), beta=0.5):
    """Frangi et al. (1998) vesselness for bright tubular structures (Hessian eigen-analysis)."""
    out = torch.zeros_like(v)
    for s in sigmas:
        dxx, dyy, dxy = hessian(v, s)
        tmp = torch.sqrt((dxx - dyy) ** 2 + 4 * dxy ** 2)
        e1, e2 = (dxx + dyy + tmp) / 2, (dxx + dyy - tmp) / 2
        swap = e1.abs() > e2.abs()
        l1, l2 = torch.where(swap, e2, e1), torch.where(swap, e1, e2)   # |l1| <= |l2|
        rb2 = (l1 / (l2 - 1e-10)) ** 2
        s2 = l1 ** 2 + l2 ** 2
        c = 0.5 * s2.sqrt().amax()
        vv = torch.exp(-rb2 / (2 * beta ** 2)) * (1 - torch.exp(-s2 / (2 * c ** 2 + 1e-12)))
        vv = torch.where(l2 < 0, vv, torch.zeros_like(vv))
        out = torch.maximum(out, vv)
    return out


def zscore(x, fov):
    v = x[0, 0][fov]
    return (x - v.mean()) / (v.std() + 1e-8)


def responses(rgb, fov, cfg=None):
    """All vessel-enhancement responses (z-scored inside the FOV) plus the fused map."""
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    pre = preprocess(rgb, fov, cfg)
    v = 1.0 - pre  # vessels bright
    r = {
        "mf": matched_filter(v, cfg["mf_sigmas"], cfg["mf_lengths"], cfg["n_orient"]),
        "tophat": tophat_response(v, cfg["morph_line"], cfg["morph_disk"], cfg["n_orient"]),
        "iuwt": iuwt(v, cfg["iuwt_levels"]),
        "frangi": frangi(v, cfg["frangi_sigmas"], cfg["frangi_beta"]),
    }
    r = {k: zscore(x, fov) for k, x in r.items()}
    r["fused"] = torch.stack([r[k] for k in cfg["fuse"]]).mean(0)
    r["pre"] = pre
    return r


# ----------------------------------------------------------------------------- thresholding
def reconstruct(seed, mask, max_iter=2000):
    """Binary morphological reconstruction by dilation (geodesic dilation until stability)."""
    x = (seed & mask).float()
    m = mask.float()
    for i in range(max_iter):
        y = torch.minimum(F.max_pool2d(x, 3, 1, 1), m)
        if i % 16 == 0 and torch.equal(y, x):
            break
        x = y
    return x > 0


def remove_small(binary, min_size):
    if min_size <= 0:
        return binary
    lab, n = ndimage.label(binary, structure=np.ones((3, 3)))
    if n == 0:
        return binary
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return keep[lab]


def segment(resp, fov, mode="hysteresis", thr=1.6, thr_low=0.9, min_size=30):
    """resp: (1,1,H,W) z-scored response; fov: bool tensor (H,W). Returns bool numpy (H,W)."""
    f = fov[None, None]
    if mode == "otsu":
        t = threshold_otsu(resp[0, 0][fov].float().cpu().numpy())
        b = (resp > t) & f
    elif mode == "global":
        b = (resp > thr) & f
    elif mode == "hysteresis":
        b = reconstruct((resp > thr) & f, (resp > thr_low) & f)
    else:
        raise ValueError(mode)
    return remove_small(b[0, 0].cpu().numpy(), min_size)
