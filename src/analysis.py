"""Produce figures, LaTeX tables and a key-number summary from the evaluation outputs."""
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

from classical import matched_filter_bank
from common import FIGS, RESULTS, ROOT, SWEEPS, degrade, load_case, to_t

TABLES = ROOT / "paper" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.grid": True, "grid.alpha": 0.3,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "legend.fontsize": 7})

METHODS = ["Classical", "Classical-Otsu", "U-Net-standard", "U-Net-robust", "U-Net-hybrid"]
LABEL = {"Classical": "Classical (MF+top-hat+Frangi, hysteresis)", "Classical-Otsu": "Classical (Otsu)",
         "U-Net-standard": "U-Net (standard aug.)", "U-Net-robust": "U-Net (photometric aug.)",
         "U-Net-hybrid": "U-Net (classical-enhanced input)"}
# Methods and short names reported in the paper (the other variants stay in the CSV files).
PAPER = {"Classical": "Classical", "U-Net-standard": "U-Net (standard)", "U-Net-robust": "U-Net (augmented)"}
COLOR = {"Classical": "#d62728", "Classical-Otsu": "#ff9896", "U-Net-standard": "#1f77b4",
         "U-Net-robust": "#2ca02c", "U-Net-hybrid": "#9467bd"}
STYLE = {"Classical": "-o", "Classical-Otsu": "--s", "U-Net-standard": "-^", "U-Net-robust": "-v",
         "U-Net-hybrid": "-D"}
XLABEL = {"contrast": r"contrast factor $\alpha$", "contrast_q": r"contrast factor $\alpha$",
          "illumination": r"shading strength $\beta$",
          "blur": r"Gaussian blur $\sigma_b$ (px)", "noise": r"noise $\sigma_n$ (grey levels)"}
METRIC_LABEL = {"dice": "Dice", "se_thin": "Thin-vessel sensitivity", "auc": "ROC-AUC", "cldice": "clDice",
                "se_thick": "Thick-vessel sensitivity", "mcc": "MCC", "se": "Sensitivity", "sp": "Specificity"}


def per_image(df):
    """Average U-Net seeds per image so every method has one value per (sweep, level, image)."""
    return df.groupby(["sweep", "level", "image", "method"], as_index=False).mean(numeric_only=True)


def seed_std(df, metric, sweep, level, method):
    d = df[(df.sweep == sweep) & (df.level == level) & (df.method == method)]
    return d.groupby("seed")[metric].mean().std(ddof=1) if d.seed.nunique() > 1 else np.nan


def holm(pvals):
    """Holm step-down correction for multiple comparisons."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1)
    return out


# ----------------------------------------------------------------------------- tables
def fmt(m, s=None, d=3):
    if s is None or np.isnan(s) or s == 0:
        return f"{m:.{d}f}"
    return f"{m:.{d}f}$\\pm${s:.{d}f}"


def table_clean(raw, pim, obs):
    cols = ["acc", "se", "sp", "dice", "mcc", "auc", "se_thin", "cldice"]
    head = ["Acc", "Se", "Sp", "Dice", "MCC", "AUC", "Se$_{thin}$", "clDice"]
    lines = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
             "Method & " + " & ".join(head) + r" \\", r"\midrule"]
    o = obs.mean(numeric_only=True)
    lines.append("2nd human observer & " + " & ".join("--" if c == "auc" else fmt(o[c]) for c in cols) + r" \\")
    lines.append(r"\midrule")
    clean = pim[(pim.sweep == "contrast_q") & (pim.level == 1.0)]
    for k, nm in [("filter:mf", "Matched filter"), ("filter:tophat", "Morph. top-hat"),
                  ("filter:iuwt", "IUWT wavelet"), ("filter:frangi", "Frangi (Hessian)")]:
        a = clean[clean.method == k]["auc"].mean()
        lines.append(f"{nm} (response only) & " + " & ".join(fmt(a) if c == "auc" else "--" for c in cols) + r" \\")
    lines.append(r"\midrule")
    for mth in PAPER:
        r = clean[clean.method == mth]
        vals = [fmt(r[c].mean(), seed_std(raw, c, "contrast_q", 1.0, mth)) for c in cols]
        lines.append(PAPER[mth] + " & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "clean.tex").write_text("\n".join(lines))


def table_contrast(pim):
    levels = [1.0, 0.5, 0.35, 0.25, 0.15, 0.1]
    metrics = ["dice", "se_thin", "auc"]
    lines = [r"\begin{tabular}{ll" + "c" * len(levels) + "}", r"\toprule",
             r"Metric & Method & " + " & ".join(f"$\\alpha$={l:g}" for l in levels) + r" \\", r"\midrule"]

    def values(metric, l, mth):
        d = pim[(pim.sweep == "contrast") & (pim.level == l) & (pim.method == mth)]
        return d.sort_values("image")[metric].values

    # paired tests classical vs standard U-Net, Holm-corrected over the whole table
    keys = [(m, l) for m in metrics for l in levels]
    pv = dict(zip(keys, holm([wilcoxon(values(m, l, "Classical"), values(m, l, "U-Net-standard")).pvalue
                              for m, l in keys])))
    for metric in metrics:
        for i, mth in enumerate(PAPER):
            cells = [f"{values(metric, l, mth).mean():.3f}" for l in levels]
            lines.append(f"{METRIC_LABEL[metric] if i == 0 else ''} & {PAPER[mth]} & " + " & ".join(cells) + r" \\")
        row = ["$<$0.001" if pv[(metric, l)] < 1e-3 else f"{pv[(metric, l)]:.3f}" for l in levels]
        lines.append(r" & \textit{$p$, classical vs.\ standard} & " + " & ".join(row) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    (TABLES / "contrast.tex").write_text("\n".join(lines))
    return pv


def table_morph(morph):
    mp = morph.groupby(["level", "image", "method"], as_index=False).mean(numeric_only=True)
    feats = ["density", "length", "calibre", "endpoints", "junctions"]
    head = ["Density (\\%)", "Length (px)", "Calibre (px)", "End-points", "Junctions"]
    gt = mp[(mp.method == "Ground truth")].set_index("image")
    lines = [r"\begin{tabular}{ll" + "c" * len(feats) + "}", r"\toprule",
             r"$\alpha$ & Source & " + " & ".join(head) + r" \\", r"\midrule"]
    def row(name, d, alpha):
        vals = []
        for f in feats:
            v = d[f].mean()
            vals.append(f"{100 * v:.1f}" if f == "density" else (f"{v:.2f}" if f in ("calibre", "fractal_dim")
                                                                  else f"{v:.0f}"))
        return f"{alpha} & {name} & " + " & ".join(vals) + r" \\"
    lines.append(row("Ground truth", gt, "--"))
    lines.append(row("2nd observer", mp[mp.method == "2nd observer"], "--"))
    lines.append(r"\midrule")
    for l in [1.0, 0.25, 0.1]:
        for mth in PAPER:
            lines.append(row(PAPER[mth], mp[(mp.method == mth) & (mp.level == l)], f"{l:g}"))
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    (TABLES / "morph.tex").write_text("\n".join(lines))


# ----------------------------------------------------------------------------- figures
def save(fig, name, **kw):
    fig.savefig(FIGS / name, **kw)
    if name.endswith(".pdf"):
        fig.savefig(FIGS / (name[:-4] + ".png"), dpi=110)


def fig_sweeps(raw, pim, metric, fname, legend=True):
    titles = {"contrast": "(a) contrast + noise floor", "contrast_q": "(b) contrast only",
              "illumination": "(c) uneven illumination", "blur": "(d) blur (unseen in aug.)",
              "noise": "(e) additive noise"}
    fig, axs = plt.subplots(1, 5, figsize=(7.16, 1.9), sharey=True)
    for ax, (sweep, levels) in zip(axs, SWEEPS.items()):
        for mth in PAPER:
            d = pim[(pim.sweep == sweep) & (pim.method == mth)]
            m = d.groupby("level")[metric].mean().reindex(levels)
            s = d.groupby("level")[metric].sem().reindex(levels)
            ax.plot(levels, m.values, STYLE[mth], color=COLOR[mth], ms=3, lw=1.1, label=PAPER[mth])
            ax.fill_between(levels, m - s, m + s, color=COLOR[mth], alpha=0.15, lw=0)
        ax.set_xlabel(XLABEL[sweep])
        if sweep.startswith("contrast"):
            ax.invert_xaxis()
        ax.set_title(titles[sweep], fontsize=7)
    axs[0].set_ylabel(METRIC_LABEL[metric])
    if legend:
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.12), frameon=False)
    fig.tight_layout()
    save(fig, fname)
    plt.close(fig)


def fig_contrast_detail(pim):
    levels = SWEEPS["contrast"]
    fig, axs = plt.subplots(1, 4, figsize=(7.16, 1.9))
    for ax, metric in zip(axs, ["se_thin", "se_thick", "cldice", "auc"]):
        for mth in METHODS:
            if metric == "auc" and mth == "Classical-Otsu":
                continue
            d = pim[(pim.sweep == "contrast") & (pim.method == mth)]
            m = d.groupby("level")[metric].mean().reindex(levels)
            ax.plot(levels, m.values, STYLE[mth], color=COLOR[mth], ms=3, lw=1.1, label=LABEL[mth])
        if metric == "auc":
            for k, c in [("filter:mf", "#8c564b"), ("filter:tophat", "#e377c2"), ("filter:iuwt", "#7f7f7f"),
                         ("filter:frangi", "#bcbd22")]:
                d = pim[(pim.sweep == "contrast") & (pim.method == k)]
                ax.plot(levels, d.groupby("level")["auc"].mean().reindex(levels).values, ":", color=c, lw=1.2,
                        label=k.split(":")[1])
            hh, ll = ax.get_legend_handles_labels()
            ax.legend(hh[-4:], ll[-4:], loc="lower left", fontsize=5.5, ncol=2, handlelength=1.5,
                      title="single filters", title_fontsize=5.5)
        ax.invert_xaxis()
        ax.set_xlabel(r"contrast factor $\alpha$")
        ax.set_title(METRIC_LABEL[metric], fontsize=8)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.17), frameon=False)
    fig.tight_layout()
    save(fig, "contrast_detail.pdf")
    plt.close(fig)


def overlay(pred, gt, fov):
    """TP white, FN (missed) blue, FP (spurious) red on black."""
    img = np.zeros(gt.shape + (3,))
    img[pred & gt] = 1
    img[~pred & gt] = (0.2, 0.5, 1.0)
    img[pred & ~gt] = (1.0, 0.25, 0.2)
    img[~fov] = 0.15
    return img


def fig_pipeline(ex):
    i = 1
    k = f"contrast_1.0_{i}"
    rgb = ex[f"img_{k}"].transpose(1, 2, 0)
    panels = [(rgb, "(a) RGB input", None), (rgb[..., 1], "(b) green channel", "gray"),
              (ex[f"pre_{k}"] * ex[f"fov_{i}"], "(c) CLAHE + adaptive Wiener", "gray"),
              (ex[f"mf_{k}"], "(d) matched-filter response", "magma"),
              (ex[f"tophat_{k}"], "(e) morphological top-hat", "magma"),
              (ex[f"iuwt_{k}"], "(f) IUWT (wavelet) response", "magma"),
              (ex[f"frangi_{k}"], "(g) Frangi vesselness", "magma"),
              (ex[f"fused_{k}"], "(h) fused (MF + top-hat + Frangi)", "magma"),
              (ex[f"Classical_{k}"], "(i) classical segmentation", "gray"),
              (ex[f"prob-U-Net-standard_{k}"].astype(float), "(j) U-Net probability", "magma"),
              (ex[f"U-Net-standard_{k}"], "(k) U-Net segmentation", "gray"),
              (ex[f"gt_{i}"], "(l) manual annotation", "gray")]
    fig, axs = plt.subplots(3, 4, figsize=(7.16, 6.6))
    for ax, (im, t, cm) in zip(axs.ravel(), panels):
        if cm == "magma":
            fov = ex[f"fov_{i}"]
            lo, hi = np.percentile(im[fov], [1, 99.7])
            im = np.clip((im - lo) / (hi - lo), 0, 1) * fov
        ax.imshow(im, cmap=cm)
        ax.set_title(t, fontsize=7.5)
        ax.axis("off")
    fig.tight_layout(pad=0.3)
    save(fig, "pipeline.pdf")
    save(fig, "pipeline.png", dpi=150)
    plt.close(fig)


def fig_degradation_examples(ex):
    i = 19
    conds = [("contrast", 1.0, r"original ($\alpha$=1)"), ("contrast", 0.25, r"contrast $\alpha$=0.25"),
             ("contrast", 0.1, r"contrast $\alpha$=0.1"), ("illumination", 0.9, r"shading $\beta$=0.9"),
             ("blur", 2.5, r"blur $\sigma_b$=2.5"), ("noise", 20.0, r"noise $\sigma_n$=20")]
    rows = [("img", "input (green, auto-stretched)"), ("Classical", "Classical"), ("U-Net-standard", "U-Net std."),
            ("U-Net-robust", "U-Net photometric aug.")]
    gt, fov = ex[f"gt_{i}"], ex[f"fov_{i}"]
    fig, axs = plt.subplots(len(rows), len(conds), figsize=(7.16, 5.0))
    for c, (sw, lv, title) in enumerate(conds):
        for r, (key, rname) in enumerate(rows):
            ax = axs[r, c]
            k = f"{key}_{sw}_{lv}_{i}"
            if key == "img":
                g = ex[k][1].astype(float)
                lo, hi = np.percentile(g[fov], [0.5, 99.5])
                ax.imshow(np.clip((g - lo) / (hi - lo + 1e-6), 0, 1), cmap="gray")
                ax.set_title(title, fontsize=7.5)
            else:
                ax.imshow(overlay(ex[k], gt, fov))
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(rname, fontsize=7.5)
    fig.tight_layout(pad=0.2)
    save(fig, "degradation_examples.pdf")
    save(fig, "degradation_examples.png", dpi=150)
    plt.close(fig)


def fig_thin_zoom(ex):
    i = 1
    gt, fov = ex[f"gt_{i}"], ex[f"fov_{i}"]
    y0, x0, s = 300, 330, 160  # region temporal to the optic disc with many capillaries
    sl = (slice(y0, y0 + s), slice(x0, x0 + s))
    cols = [("contrast", 1.0, r"$\alpha$=1"), ("contrast", 0.25, r"$\alpha$=0.25"), ("contrast", 0.1, r"$\alpha$=0.1")]
    rows = [("img", "green input"), ("Classical", "Classical"), ("U-Net-standard", "U-Net std."),
            ("U-Net-robust", "U-Net photo. aug.")]
    fig, axs = plt.subplots(len(cols), len(rows), figsize=(3.5, 2.75))
    for r, (sw, lv, title) in enumerate(cols):
        for c, (key, cname) in enumerate(rows):
            ax = axs[r, c]
            if key == "img":
                g = ex[f"img_{sw}_{lv}_{i}"][1].astype(float)[sl]
                lo, hi = np.percentile(g, [0.5, 99.5])
                ax.imshow(np.clip((g - lo) / (hi - lo + 1e-6), 0, 1), cmap="gray")
            else:
                ax.imshow(overlay(ex[f"{key}_{sw}_{lv}_{i}"], gt, fov)[sl], interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(cname, fontsize=6.5)
            if c == 0:
                ax.set_ylabel(title, fontsize=7)
    fig.tight_layout(pad=0.15)
    save(fig, "thin_zoom.pdf")
    plt.close(fig)


def fig_fourier():
    """Matched-filter kernel and its DFT magnitude; radial power spectrum vs contrast."""
    k = matched_filter_bank(1.5, 11, 12)[2, 0].cpu().numpy()
    K = np.fft.fftshift(np.abs(np.fft.fft2(k, (128, 128))))
    c = load_case(1)
    rgb, fov = to_t(c["rgb"]), to_t(c["fov"], torch.bool)
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.0), gridspec_kw=dict(width_ratios=[1, 1, 1.6]))
    axs[0].imshow(k, cmap="RdBu_r", vmin=-abs(k).max(), vmax=abs(k).max())
    axs[0].set_title(r"(a) MF kernel ($\sigma$=1.5, $L$=11, $\theta$=30$^\circ$)", fontsize=7.5)
    axs[0].axis("off")
    axs[1].imshow(K, cmap="viridis", extent=[-0.5, 0.5, -0.5, 0.5])
    axs[1].set_title("(b) |DFT| of kernel (band-pass)", fontsize=7.5)
    axs[1].set_xlabel("$u$ (cycles/px)"); axs[1].set_ylabel("$v$ (cycles/px)"); axs[1].grid(False)
    ax = axs[2]
    gt = c["gt"]
    for a, col in [(1.0, "k"), (0.35, "#1f77b4"), (0.15, "#ff7f0e"), (0.1, "#d62728")]:
        x = degrade(rgb, fov, "contrast", a, seed=7)[1].cpu().numpy()
        x = np.where(c["fov"], x - x[c["fov"]].mean(), 0)
        P = np.abs(np.fft.fftshift(np.fft.fft2(x))) ** 2
        h, w = P.shape
        yy, xx = np.indices(P.shape)
        r = np.hypot((yy - h / 2) / h, (xx - w / 2) / w)
        bins = np.linspace(0, 0.5, 60)
        idx = np.digitize(r.ravel(), bins)
        prof = np.array([P.ravel()[idx == j].mean() for j in range(1, len(bins))])
        ax.semilogy(bins[1:], prof, color=col, lw=1, label=fr"$\alpha$={a:g}")
    ax.axvspan(1 / 12, 1 / 3, color="green", alpha=0.1, label="vessel band (2-6 px widths)")
    ax.set_xlabel("radial frequency (cycles/px)"); ax.set_ylabel("power")
    ax.set_title("(c) radial power spectrum of the green channel", fontsize=7.5)
    ax.legend(fontsize=6)
    fig.tight_layout()
    save(fig, "fourier.pdf")
    plt.close(fig)


def fig_training():
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    for v, col in [("standard", COLOR["U-Net-standard"]), ("robust", COLOR["U-Net-robust"]),
                   ("hybrid", COLOR["U-Net-hybrid"])]:
        for s in range(3):
            m = json.load(open(RESULTS / "models" / f"unet_{v}_s{s}.json"))
            lg = pd.DataFrame(m["log"])
            ax.plot(lg["iter"], lg["val_dice"], color=col, lw=0.8, alpha=0.8,
                    label=LABEL[f"U-Net-{v}"] if s == 0 else None)
    ax.set_xlabel("training iteration"); ax.set_ylabel("validation Dice")
    ax.set_ylim(0.7, 0.84)
    ax.legend(fontsize=6)
    fig.tight_layout()
    save(fig, "training.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------- summary
def breakdown_level(pim, method, metric="dice", frac=0.9):
    d = pim[(pim.sweep == "contrast") & (pim.method == method)].groupby("level")[metric].mean()
    ref = d.loc[1.0]
    ok = [l for l in sorted(d.index, reverse=True) if d.loc[l] >= frac * ref]
    below = [l for l in sorted(d.index, reverse=True) if d.loc[l] < frac * ref]
    return below[0] if below else None


def main():
    raw = pd.read_csv(RESULTS / "metrics.csv")
    pim = per_image(raw)
    obs = pd.read_csv(RESULTS / "observer.csv")
    morph = pd.read_csv(RESULTS / "morph.csv")
    ex = dict(np.load(RESULTS / "examples.npz"))

    table_clean(raw, pim, obs)
    pv = table_contrast(pim)
    table_morph(morph)
    fig_sweeps(raw, pim, "dice", "sweeps_dice.pdf")
    fig_sweeps(raw, pim, "se_thin", "sweeps_thin.pdf", legend=False)
    fig_contrast_detail(pim)
    fig_pipeline(ex)
    fig_degradation_examples(ex)
    fig_thin_zoom(ex)
    fig_fourier()
    fig_training()

    summ = {}
    for sw, levels in SWEEPS.items():
        for l in levels:
            d = pim[(pim.sweep == sw) & (pim.level == l)]
            for mth in METHODS + ["filter:mf", "filter:tophat", "filter:iuwt", "filter:frangi"]:
                r = d[d.method == mth].mean(numeric_only=True)
                summ[f"{sw}|{l}|{mth}"] = {k: round(float(r[k]), 4) for k in
                                          ["dice", "se", "sp", "acc", "mcc", "auc", "ap", "se_thin", "se_thick",
                                           "cl_thin", "cldice"] if k in r and not math.isnan(r[k])}
    summ["breakdown_dice_90pct"] = {m: breakdown_level(pim, m) for m in METHODS}
    summ["breakdown_thin_90pct"] = {m: breakdown_level(pim, m, "se_thin") for m in METHODS}
    summ["wilcoxon"] = {f"{k[0]}|{k[1]}": float(v) for k, v in pv.items()}
    summ["observer"] = obs.mean(numeric_only=True).round(4).to_dict()
    summ["timing"] = json.load(open(RESULTS / "timing.json"))
    summ["unet_meta"] = {f"{v}_s{s}": {k: json.load(open(RESULTS / "models" / f"unet_{v}_s{s}.json"))[k]
                                       for k in ["best_val_dice", "threshold", "train_time_s", "params"]}
                         for v in ["standard", "robust", "hybrid"] for s in range(3)}
    summ["seed_std_clean_dice"] = {m: float(seed_std(raw, "dice", "contrast_q", 1.0, m)) for m in METHODS}
    json.dump(summ, open(RESULTS / "summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if not "|" in k}, indent=1))


if __name__ == "__main__":
    main()
