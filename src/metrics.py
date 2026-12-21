"""Pixel, thin-vessel, topology and morphometric metrics for vessel segmentation."""
import numpy as np
import torch
from scipy import ndimage
from skimage.morphology import skeletonize

from common import DEVICE


def auc_gpu(score, label):
    """ROC-AUC and average precision from 1-D tensors on the GPU."""
    order = torch.argsort(score, descending=True)
    y = label[order].float()
    tp = torch.cumsum(y, 0)
    fp = torch.cumsum(1 - y, 0)
    P, N = tp[-1], fp[-1]
    tpr = torch.cat([torch.zeros(1, device=y.device), tp / P])
    fpr = torch.cat([torch.zeros(1, device=y.device), fp / N])
    roc = torch.trapz(tpr, fpr).item()
    prec = tp / (tp + fp)
    ap = (prec * y).sum().item() / P.item()
    return roc, ap


_width_cache = {}


def vessel_width_classes(gt, key=None):
    """Split GT vessel pixels into thin (calibre <= 2 px) and thick ones using the local radius
    measured on the GT skeleton and propagated to every vessel pixel. Also returns the skeleton."""
    if key is not None and key in _width_cache:
        return _width_cache[key]
    skel = skeletonize(gt)
    dist = ndimage.distance_transform_edt(gt)
    _, (iy, ix) = ndimage.distance_transform_edt(~skel, return_indices=True)
    radius = dist[iy, ix]
    thin = gt & (radius < 2)
    thick = gt & ~thin
    out = (thin, thick, skel, skel & (dist < 2))
    if key is not None:
        _width_cache[key] = out
    return out


def segmentation_metrics(pred, gt, fov, prob=None, key=None):
    """pred, gt, fov: bool numpy arrays. prob: optional float numpy score map for AUC."""
    p, g = pred[fov], gt[fov]
    tp = np.sum(p & g); tn = np.sum(~p & ~g); fp = np.sum(p & ~g); fn = np.sum(~p & g)
    se = tp / (tp + fn); sp = tn / (tn + fp)
    prec = tp / max(tp + fp, 1)
    dice = 2 * tp / max(2 * tp + fp + fn, 1)
    mcc_den = np.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = (float(tp) * tn - float(fp) * fn) / mcc_den if mcc_den > 0 else 0.0
    m = dict(acc=(tp + tn) / p.size, se=se, sp=sp, prec=prec, dice=dice, mcc=mcc)

    thin, thick, skel_gt, skel_thin = vessel_width_classes(gt, key)
    m["se_thin"] = (pred & thin).sum() / max(thin.sum(), 1)
    m["se_thick"] = (pred & thick).sum() / max(thick.sum(), 1)
    m["cl_thin"] = (pred & skel_thin).sum() / max(skel_thin.sum(), 1)

    skel_p = skeletonize(pred)
    tprec = (skel_p & gt).sum() / max(skel_p.sum(), 1)
    tsens = (skel_gt & pred).sum() / max(skel_gt.sum(), 1)
    m["cldice"] = 2 * tprec * tsens / max(tprec + tsens, 1e-8)

    if prob is not None:
        fv = torch.as_tensor(fov, device=DEVICE)
        s = torch.as_tensor(prob, device=DEVICE, dtype=torch.float32)[fv]
        lab = torch.as_tensor(gt, device=DEVICE)[fv]
        m["auc"], m["ap"] = auc_gpu(s, lab)
    return m


def morphometrics(binary, fov):
    """Vascular feature description of a binary vessel map."""
    b = binary & fov
    skel = skeletonize(b)
    nb = ndimage.convolve(skel.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") - 1
    nb = nb * skel
    ends = (skel & (nb == 1)).sum()
    junc_px = skel & (nb >= 3)
    n_junc = ndimage.label(junc_px, structure=np.ones((3, 3)))[1]
    n_comp = ndimage.label(b, structure=np.ones((3, 3)))[1]
    length = skel.sum()
    return dict(
        density=b.sum() / fov.sum(),
        length=float(length),
        calibre=b.sum() / max(length, 1),
        endpoints=float(ends),
        junctions=float(n_junc),
        components=float(n_comp),
        fractal_dim=box_counting_dimension(b),
    )


def box_counting_dimension(b):
    sizes = 2 ** np.arange(1, 8)
    counts = []
    h, w = b.shape
    for s in sizes:
        H, W = int(np.ceil(h / s)) * s, int(np.ceil(w / s)) * s
        pad = np.zeros((H, W), bool)
        pad[:h, :w] = b
        blocks = pad.reshape(H // s, s, W // s, s).any(axis=(1, 3))
        counts.append(max(blocks.sum(), 1))
    slope = np.polyfit(np.log(1.0 / sizes), np.log(counts), 1)[0]
    return float(slope)
