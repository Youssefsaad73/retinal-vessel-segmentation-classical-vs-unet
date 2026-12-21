"""Evaluate classical and U-Net methods on the DRIVE test set under controlled degradations.

Outputs
  results/metrics.csv      per (sweep, level, image, method, seed) segmentation metrics
  results/morph.csv        vascular morphometrics (contrast sweep) for GT and methods
  results/observer.csv     second human observer vs first observer (clean images)
  results/timing.json      GPU run-time per image
  results/examples.npz     example maps for figures
"""
import json
import time

import numpy as np
import pandas as pd
import torch

from classical import responses, segment
from common import DEVICE, RESULTS, SWEEPS, TEST_IDS, degrade, ensure_dirs, load_split, to_t
from metrics import auc_gpu, morphometrics, segmentation_metrics
from unet import load_model, make_input, predict

VARIANTS = ["standard", "robust", "hybrid"]
SEEDS = [0, 1, 2]
EXAMPLE_IDS = [1, 3, 19]
EXAMPLE_LEVELS = {("contrast", 1.0), ("contrast", 0.25), ("contrast", 0.1), ("illumination", 0.9),
                  ("blur", 2.5), ("noise", 20.0)}


def main():
    ensure_dirs()
    torch.backends.cudnn.benchmark = True
    cfg = json.load(open(RESULTS / "classical_cfg.json"))
    cases = load_split(TEST_IDS)
    for c in cases:
        c["rgb_t"], c["fov_t"] = to_t(c["rgb"]), to_t(c["fov"], torch.bool)
        c["gt_t"] = to_t(c["gt"], torch.bool)
    models = {(v, s): load_model(v, s) for v in VARIANTS for s in SEEDS}

    rows, morph, examples = [], [], {}
    t_classical, t_unet = [], []

    obs = []
    for c in cases:
        m = segmentation_metrics(c["gt2"], c["gt"], c["fov"], key=("test", c["id"]))
        obs.append(dict(image=c["id"], **m))
    pd.DataFrame(obs).to_csv(RESULTS / "observer.csv", index=False)

    for sweep, levels in SWEEPS.items():
        for li, level in enumerate(levels):
            t0 = time.time()
            for c in cases:
                rgb = degrade(c["rgb_t"], c["fov_t"], sweep, level, seed=1000 * c["id"] + li)
                key = ("test", c["id"])
                base = dict(sweep=sweep, level=level, image=c["id"])
                ex = (c["id"] in EXAMPLE_IDS) and ((sweep, level) in EXAMPLE_LEVELS)
                if ex:
                    examples[f"img_{sweep}_{level}_{c['id']}"] = rgb.cpu().numpy().astype(np.uint8)

                torch.cuda.synchronize(); t = time.time()
                r = responses(rgb, c["fov_t"], cfg)
                b_h = segment(r["fused"], c["fov_t"], "hysteresis", cfg["thr"], cfg["thr_low"], cfg["min_size"])
                torch.cuda.synchronize(); t_classical.append(time.time() - t)
                b_o = segment(r["fused"], c["fov_t"], "otsu", min_size=cfg["otsu_min_size"])
                fused = r["fused"][0, 0].cpu().numpy()
                for name, b in [("Classical", b_h), ("Classical-Otsu", b_o)]:
                    m = segmentation_metrics(b, c["gt"], c["fov"], fused, key=key)
                    rows.append(dict(base, method=name, seed=0, **m))
                    if sweep == "contrast":
                        morph.append(dict(base, method=name, seed=0, **morphometrics(b, c["fov"])))
                for k in ["mf", "tophat", "iuwt", "frangi"]:
                    roc, ap = auc_gpu(r[k][0, 0][c["fov_t"]], c["gt_t"][c["fov_t"]])
                    rows.append(dict(base, method=f"filter:{k}", seed=0, auc=roc, ap=ap))
                if ex:
                    examples[f"pre_{sweep}_{level}_{c['id']}"] = r["pre"][0, 0].cpu().numpy()
                    examples[f"fused_{sweep}_{level}_{c['id']}"] = fused
                    examples[f"Classical_{sweep}_{level}_{c['id']}"] = b_h
                    for k in ["mf", "tophat", "iuwt", "frangi"]:
                        examples[f"{k}_{sweep}_{level}_{c['id']}"] = r[k][0, 0].cpu().numpy()

                if sweep == "contrast" and li == 0:
                    morph.append(dict(base, method="Ground truth", seed=0, **morphometrics(c["gt"], c["fov"])))
                    morph.append(dict(base, method="2nd observer", seed=0, **morphometrics(c["gt2"], c["fov"])))

                for v in VARIANTS:
                    inp = make_input(rgb, c["fov_t"], v)
                    for s in SEEDS:
                        model, thr = models[(v, s)]
                        torch.cuda.synchronize(); t = time.time()
                        p = predict(model, inp)
                        b = ((p > thr) & c["fov_t"]).cpu().numpy()
                        torch.cuda.synchronize(); t_unet.append(time.time() - t)
                        pn = p.cpu().numpy()
                        name = f"U-Net-{v}"
                        m = segmentation_metrics(b, c["gt"], c["fov"], pn, key=key)
                        rows.append(dict(base, method=name, seed=s, **m))
                        if sweep == "contrast":
                            morph.append(dict(base, method=name, seed=s, **morphometrics(b, c["fov"])))
                        if ex and s == 0:
                            examples[f"{name}_{sweep}_{level}_{c['id']}"] = b
                            examples[f"prob-{name}_{sweep}_{level}_{c['id']}"] = pn.astype(np.float16)
                if ex:
                    examples[f"gt_{c['id']}"] = c["gt"]
                    examples[f"fov_{c['id']}"] = c["fov"]
            df = pd.DataFrame(rows)
            cur = df[(df.sweep == sweep) & (df.level == level) & ~df.method.str.startswith("filter")]
            summ = cur.groupby("method")[["dice", "auc", "se_thin"]].mean().round(4)
            print(f"== {sweep} {level} ({time.time() - t0:.0f}s)\n{summ.to_string()}", flush=True)

    pd.DataFrame(rows).to_csv(RESULTS / "metrics.csv", index=False)
    pd.DataFrame(morph).to_csv(RESULTS / "morph.csv", index=False)
    np.savez_compressed(RESULTS / "examples.npz", **examples)
    json.dump(dict(classical_ms=1000 * float(np.median(t_classical)), unet_ms=1000 * float(np.median(t_unet)),
                   gpu=torch.cuda.get_device_name(0)), open(RESULTS / "timing.json", "w"), indent=2)


if __name__ == "__main__":
    main()
