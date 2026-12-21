"""Tune classical-pipeline parameters on the 20 DRIVE training images only.

Stage 1: coordinate search of preprocessing / filter parameters maximising mean ROC-AUC of the
fused response. Stage 2: grid search of the thresholding parameters (global, hysteresis,
minimum component size) maximising mean Dice. The selected configuration is written to
results/classical_cfg.json and the search trace to results/classical_tuning.csv.
"""
import itertools
import json
import sys

import numpy as np
import pandas as pd
import torch

from classical import DEFAULT_CFG, responses, segment
from common import RESULTS, TRAIN_IDS, ensure_dirs, load_split, to_t
from metrics import auc_gpu

SEARCH = [
    ("gray", ["green", "luminance", "pca"]),
    ("fov_erode", [0, 2, 4, 6]),
    ("homomorphic", [False, True]),
    ("homo_gh", [1.0, 1.2, 1.6]),
    ("homo_period", [25.0, 40.0, 80.0]),
    ("clahe_clip", [1.0, 2.0, 3.0, 4.0]),
    ("clahe_grid", [4, 8, 16]),
    ("wiener", [False, True]),
    ("wiener_k", [3, 5]),
    ("mf_sigmas", [(1.0,), (1.0, 1.5), (1.0, 1.5, 2.0), (1.5, 2.0)]),
    ("mf_lengths", [(5, 7, 9), (7, 9, 11), (9, 11, 13)]),
    ("morph_line", [7, 11, 15]),
    ("morph_disk", [4, 6, 8]),
    ("iuwt_levels", [(1, 2), (2, 3), (1, 2, 3), (2, 3, 4)]),
    ("frangi_sigmas", [(1.0, 1.5, 2.0), (1.0, 1.5, 2.0, 3.0), (0.75, 1.0, 1.5, 2.0)]),
    ("fuse", [("mf", "tophat", "iuwt", "frangi"), ("mf", "tophat"), ("mf", "tophat", "frangi"),
              ("mf", "tophat", "iuwt"), ("tophat", "frangi")]),
]


def dice(pred, gt, fov):
    p, g = pred[fov], gt[fov]
    return 2 * (p & g).sum() / max(p.sum() + g.sum(), 1)


def evaluate_auc(cases, cfg):
    res = {k: [] for k in ["mf", "tophat", "iuwt", "frangi", "fused"]}
    for c in cases:
        r = responses(c["rgb_t"], c["fov_t"], cfg)
        for k in res:
            res[k].append(auc_gpu(r[k][0, 0][c["fov_t"]], c["gt_t"][c["fov_t"]])[0])
    return {k: float(np.mean(v)) for k, v in res.items()}


def main():
    ensure_dirs()
    cases = load_split(TRAIN_IDS)
    for c in cases:
        c["rgb_t"], c["fov_t"], c["gt_t"] = to_t(c["rgb"]), to_t(c["fov"], torch.bool), to_t(c["gt"], torch.bool)

    cfg = dict(DEFAULT_CFG)
    cfg.update(homomorphic=False)
    trace = []
    thresholds_only = "--thresholds-only" in sys.argv
    if thresholds_only:
        cfg = json.load(open(RESULTS / "classical_cfg.json"))
    best = evaluate_auc(cases, cfg)["fused"]
    for sweep in range(0 if thresholds_only else 2):
        for key, values in SEARCH:
            scores = {}
            for v in values:
                trial = {**cfg, key: v}
                a = evaluate_auc(cases, trial)
                scores[v] = a["fused"]
                trace.append(dict(sweep=sweep, param=key, value=str(v), **a))
            v_best = max(scores, key=scores.get)
            if scores[v_best] > best + 1e-4:
                cfg[key], best = v_best, scores[v_best]
            print(f"sweep {sweep} {key:14s} -> {cfg[key]!s:28s} fused AUC {best:.4f}", flush=True)
    if not thresholds_only:
        pd.DataFrame(trace).to_csv(RESULTS / "classical_tuning.csv", index=False)

    # Threshold tuning (Dice) on cached fused responses.
    resp = [responses(c["rgb_t"], c["fov_t"], cfg)["fused"] for c in cases]
    rows = []
    for mode, thr, low, ms in itertools.chain(
            [("global", t, None, s) for t in np.arange(-0.2, 2.01, 0.1) for s in (0, 20, 50, 100)],
            [("hysteresis", t, l, s) for t in np.arange(0.4, 3.01, 0.2) for l in np.arange(-0.2, 1.21, 0.1)
             if l < t for s in (20, 50, 100)],
            [("otsu", None, None, s) for s in (0, 20, 50, 100)]):
        d = [dice(segment(r, c["fov_t"], mode, thr or 0, low or 0, ms), c["gt"], c["fov"])
             for r, c in zip(resp, cases)]
        rows.append(dict(mode=mode, thr=thr, thr_low=low, min_size=ms, dice=float(np.mean(d))))
    th = pd.DataFrame(rows)
    th.to_csv(RESULTS / "classical_threshold_tuning.csv", index=False)
    for mode in ["global", "hysteresis", "otsu"]:
        print(th[th["mode"] == mode].sort_values("dice", ascending=False).head(3).to_string())
    bh = th[th["mode"] == "hysteresis"].sort_values("dice", ascending=False).iloc[0]
    bg = th[th["mode"] == "global"].sort_values("dice", ascending=False).iloc[0]
    bo = th[th["mode"] == "otsu"].sort_values("dice", ascending=False).iloc[0]
    cfg.update(thr_mode="hysteresis", thr=float(bh.thr), thr_low=float(bh.thr_low), min_size=int(bh.min_size),
               global_thr=float(bg.thr), global_min_size=int(bg.min_size), otsu_min_size=int(bo.min_size))
    with open(RESULTS / "classical_cfg.json", "w") as f:
        json.dump(cfg, f, indent=2)
    print(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    main()
