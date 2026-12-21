# Retinal vessel segmentation: classical filtering vs. U-Net

EE6553 Fundamentals of Digital Image Processing, course project.

Research question: can classical filters preserve thin vessels as well as deep learning when image contrast is reduced?

## Repository layout
```
src/
  common.py           data loading and degradation models (contrast, illumination, blur, noise)
  classical.py        classical pipeline (CLAHE, adaptive Wiener, matched filter, top-hat, Frangi, hysteresis)
  tune_classical.py   parameter search on the training images
  unet.py             U-Net training (--variant standard|robust|hybrid --seed N)
  metrics.py          pixel, thin-vessel, clDice and morphometric metrics
  evaluate.py         all methods under all degradations on the test images
  analysis.py         tables, figures and summary.json
results/
  classical_cfg.json  selected classical parameters
  *.csv               per-image metrics, tuning traces, morphometrics, second observer
  summary.json        key numbers
  models/             trained U-Net weights and training logs (3 variants x 3 seeds)
  logs/               console output of each step
```

## Data
Download the DRIVE dataset from the [official website](https://drive.grand-challenge.org/) and place it as:
```
data/DRIVE/training/{images,mask,1st_manual}/
data/DRIVE/test/{images,mask,1st_manual,2nd_manual}/
```

## Reproduce
Requires an NVIDIA GPU and Python 3.9.
```
pip install -r requirements.txt
cd src
python tune_classical.py
for v in standard robust hybrid; do for s in 0 1 2; do python unet.py --variant $v --seed $s; done; done
python evaluate.py
python analysis.py
```
`analysis.py` needs `results/examples.npz`, which `evaluate.py` creates. Figures and tables are written to `paper/figures` and `paper/tables`.
