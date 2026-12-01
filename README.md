# Is the Second Backbone Necessary? A Controlled Study of AWD-YOLO on DAWN

A controlled, re-implementation study of **AWD-YOLO** (Yuan et al., *Scientific Reports* 16:338), a dual-backbone YOLOv8n detector for adverse-weather object detection. The study asks which of AWD-YOLO's components actually produce its reported gains, and whether a **lightweight single-backbone model** (YOLOv8n + P2 head + one small attention module) can match it at a fraction of the cost.

Everything lives in one notebook, [`awd_yolo_final_FAST.ipynb`](awd_yolo_final_FAST.ipynb): dataset conversion, weather-specific preprocessing, all model definitions, training, efficiency measurement, statistics, tables and figures.

---

## Research questions

1. **Attribution.** The original paper reports the dual backbone and the P2 (stride-4) head together in one ablation step, and its YOLOv8n baseline never sees the preprocessed images. Which part of the gain comes from preprocessing, the P2 head, the second backbone, and the custom fusion modules (DFSE, DCA, FLRSA)?
2. **Efficiency.** Can a single backbone with a P2 head and one attention module (SimAM, ECA or Coordinate Attention) recover most of AWD-YOLO's accuracy with far fewer parameters, FLOPs and less latency?

## Key findings

All numbers are test-set mAP50 on DAWN, mean ± std over seeds, 100 epochs, random initialisation unless marked *pt* (COCO-pretrained).

| Model | Seeds | Params (M) | GFLOPs | GPU ms | End-to-end ms\* | Test mAP50 | Test mAP50-95 |
|---|---|---|---|---|---|---|---|
| YOLOv8n, raw images | 3 | 3.01 | 8.1 | 6.5 | 6.5 | 43.3 ± 1.5 | 25.4 ± 0.5 |
| YOLOv8n, preprocessed | 3 | 3.01 | 8.1 | 11.0 | 180.2 | 45.6 ± 1.5 | 27.1 ± 0.7 |
| YOLOv8n + P2, preprocessed | 1 | 2.92 | 12.2 | 17.1 | 245.2 | 44.6 | 26.0 |
| AWD-YOLO, concat only (no DFSE/DCA/FLRSA) | 1 | 4.34 | 15.6 | 15.9 | 242.7 | 40.0 | 23.9 |
| **AWD-YOLO, full re-implementation** | 3 | 4.99 | 16.8 | 18.4 | 245.2 | 39.7 ± 2.8 | 22.9 ± 0.3 |
| **Lightweight (P2 + SimAM), preprocessed** | 3 | 2.92 | 12.2 | 12.4 | 239.2 | 42.6 ± 2.3 | 25.7 ± 2.0 |
| Lightweight (P2 + SimAM), raw images | 3 | 2.92 | 12.2 | 11.9 | 11.9 | 43.6 ± 1.3 | 25.6 ± 0.9 |
| YOLOv8n, raw images (*pt*) | 3 | 3.13 | 8.6 | 7.7 | 7.7 | **61.2 ± 1.8** | **37.1 ± 1.6** |
| YOLOv8n, preprocessed (*pt*) | 3 | 3.13 | 8.6 | 8.3 | 182.9 | 58.5 ± 2.2 | 35.6 ± 1.8 |

\* GPU network latency plus CPU weather preprocessing (median 148.5 ms per image at full resolution, single thread). Measured on an NVIDIA GTX 1650, batch 1, FP32, 640×640, no NMS.

What the evidence supports (Welch's t-test where both sides have ≥ 2 seeds):

- **The lightweight model matches the AWD-YOLO re-implementation** (42.6 vs 39.7 mAP50; difference not significant, p = 0.24) with **59 % of the parameters, 72 % of the GFLOPs and 67 % of the GPU latency**.
- **The second backbone does not help** under this protocol: adding it on top of a single-backbone P2 model lowers mAP50 by 4.5 points (single seed, but larger than 2× the seed std). The DFSE + DCA + FLRSA fusion modules add −0.3 points over plain concatenation (within noise).
- **AWD-YOLO is significantly worse than a fair baseline**, i.e. YOLOv8n trained on the same preprocessed images (−5.9 mAP50, p = 0.046).
- **Weather preprocessing gives no significant gain** (+2.4 with random init, p = 0.13; −2.6 with COCO-pretrained init, p = 0.19), yet it dominates end-to-end latency: the lightweight model runs at 11.9 ms on raw images versus 239.2 ms with preprocessing.
- **Initialisation matters more than any architectural change**: COCO-pretrained YOLOv8n gains +17.9 mAP50 over random init (p < 0.001) and exceeds the paper's reported baseline (61.2 vs 52.3).

![Accuracy versus parameters, GFLOPs and end-to-end latency](assets/headline_comparison.png)

## Method overview

| Step | What the notebook does |
|---|---|
| 1 | Downloads DAWN via `kagglehub`, converts it to YOLO format with 5 classes (person, car, bus, truck, bicycle/motorcycle merged) and creates a fixed 70/15/15 split stratified by weather, saved to `split.json` |
| 2 | Re-implements the paper's weather-specific preprocessing and writes a second, preprocessed copy of the dataset |
| 3 | Trains YOLOv8n and YOLOv8n-P2 on raw and preprocessed images |
| 4 | Re-implements AWD-YOLO (dual backbone, DFSE, DCA, FLRSA) plus two controls |
| 5 | Builds the lightweight variant (P2 head + SimAM / ECA / CoordAtt after SPPF), optional 6-channel early fusion (E2) and weather-specific training augmentation |
| 6 | Reports mAP, P, R, params, GFLOPs, GPU/CPU latency (with and without preprocessing), per-class and per-weather results over multiple seeds |
| 7 | Sanity check against the paper's baseline, claims check, attribution and significance tables, paper-vs-ours table, auto-generated `report.md` |

### Weather-specific preprocessing

| Weather | Pipeline |
|---|---|
| Fog | Dark-channel-prior dehazing (patch 15, ω = 0.95, t₀ = 0.1, guided-filter refinement) |
| Snow | Dehazing + adaptive gamma |
| Rain | Dehazing if the image looks hazy (SSIM > 0.8 between the grey image and its blurred copy), otherwise CLAHE in YUV + median filter + sharpening |
| Sand | Per-channel histogram equalisation + adaptive gamma + median filter |

The SSIM routing rule, the DCP parameters and per-channel equalisation are not specified in the original paper; these are the readings used here.

![Raw versus preprocessed examples for each weather type](assets/preprocessing_examples.png)

### Models compared

- **YOLOv8n / YOLOv8n-P2**: stock Ultralytics configurations.
- **AWD-YOLO re-implementation**: a custom `DetectionModel` with a 6-channel input `[raw | preprocessed]` and two YOLOv8n backbones. Hierarchical fusion concatenates at P2/P3, applies DFSE at P4 and DCA (+ FLRSA) at P5.
- **Controls**: `awd_concat` removes DFSE/DCA/FLRSA (do the custom modules matter?); `awd_rawraw` feeds the raw image to both backbones (is it only extra capacity?).
- **Lightweight**: single YOLOv8n backbone + P2 head + one attention module after SPPF. The module is chosen on **validation** mAP50; SimAM won (40.9 vs 39.5 ECA vs 38.8 CoordAtt on val).
- **E2 (optional)**: the lightweight model with a 6-channel early-fusion input.

### Fairness controls

Every model shares the same split, optimiser (SGD, lr0 0.01, momentum 0.937, weight decay 5e-4), augmentation and initialisation. HSV jitter and Albumentations are disabled for all models so augmentation is identical, and the dual-input dataset applies the same geometric augmentation to both views. Model selection uses the validation split only, and the paper's numbers are used only in the final comparison table.

## Repository structure

```
.
├── awd_yolo_final_FAST.ipynb    # the complete study
├── assets/                      # figures used in this README
└── README.md
```

Running the notebook creates a working directory with:

```
work/
├── weather_aug.py        # synthetic fog / rain / snow / sand training augmentation
├── custom_modules.py     # SimAM, ECA, CoordAtt, AWD-YOLO modules, dual-input dataset, WIoU v3
├── dawn_yolo/            # raw/ and pre/ datasets in YOLO format + split.json
├── runs/                 # Ultralytics training runs and weights
├── results/              # one JSON per finished run (used for caching and resuming)
├── tables/               # CSV tables (main, per-class, per-weather, attribution, significance)
├── figs/                 # figures
├── report.md             # auto-generated summary with caveats
└── paper_bundle.zip      # tables + figures + report for the write-up
```

## Getting started

### Requirements

- Python 3.10+
- PyTorch with CUDA (tested with torch 2.14.1 + CUDA 12.6)
- Ultralytics 8.4.x (tested with 8.4.213)
- `opencv-python`, `scikit-image`, `numpy`, `pandas`, `scipy`, `matplotlib`, `kagglehub`

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install "ultralytics>=8.4,<8.5" opencv-python scikit-image numpy pandas scipy matplotlib kagglehub
```

The settings cell stops with an error if PyTorch cannot see a GPU (`REQUIRE_GPU = True`). A CPU-only PyTorch build trains at roughly 3 minutes per epoch; reinstall the CUDA build if the settings cell does not print `device: 0`.

### Dataset

The notebook downloads [DAWN (Detection in Adverse Weather Nature)](https://www.kaggle.com/datasets/orvile/dawn-detection-in-adverse-weather-nature) automatically through `kagglehub`, so a configured Kaggle account is needed. DAWN contains 1,027 images across four weather types:

| Weather | Train | Val | Test |
|---|---|---|---|
| Fog | 210 | 45 | 45 |
| Rain | 140 | 30 | 30 |
| Sand | 226 | 48 | 49 |
| Snow | 143 | 31 | 30 |

### Running

1. Open the notebook and adjust the **settings cell** (`EPOCHS`, `SEEDS`, `BATCH`, `RUN_EXTRAS`, `LIGHT_CHOICE`). The `WORK` path is pinned to a local folder; change it to suit your machine.
2. Set `SMOKE_TEST = True` for a first pass (2 epochs, 20 % of training data, 1 seed) to confirm the pipeline runs. All mAP values will be close to zero in this mode.
3. Set `SMOKE_TEST = False`, then **Run All** up to and including the `EXPERIMENTS = {` cell.
4. Run the training cells one at a time, top to bottom. Each finished run is saved to `results/*.json` and skipped on re-run, so training can be stopped and resumed at any point (including across Kaggle sessions).
5. Run the aggregation and analysis cells to produce the tables, figures, `report.md` and `paper_bundle.zip`.

Approximate per-epoch training time on a GTX 1650 (4 GB): YOLOv8n 0.5 min, lightweight 0.8 min, YOLOv8n-P2 2.4 min, AWD-YOLO 2.8 min.

## Known issues and limitations

- **Small dataset, noisy metrics.** About 150 test images in total and 30–49 per weather type. The bus (25 test instances) and bicycle/motorcycle (9) classes give unreliable per-class AP, and differences below about 2 mAP points are within seed noise.
- **Seeds.** Several configurations (`v8n_p2_pre`, `awd_concat`, `light_eca_pre`, `light_ca_pre`) have one seed only; comparisons involving them are indicative, not statistically supported.
- **Baseline gap.** The random-init YOLOv8n baseline reaches 43.3 mAP50 versus 52.3 reported. Likely causes: random versus COCO-pretrained initialisation (confirmed as the largest factor), 100 versus 300 epochs, colour augmentation disabled, and an unknown original split.
- **AWD-YOLO is a re-implementation from the paper text**, as no code was released. Several hyper-parameters are unspecified, so absolute numbers are approximate. The paper reports 228.2 M parameters, which two width-0.25 YOLOv8n backbones plus the described modules cannot reach; this re-implementation has 4.99 M.
- **AWD-YOLO was trained from random initialisation only**; the COCO-pretrained backbone transfer was applied to the single-backbone models.
- **Pending checks.** `light_simam_raw_pt` currently reports exactly the same metrics as `light_simam_raw`, and the trained `v8n_p2_pre` run reports the same parameter count as the lightweight model (2.92 M) rather than the stock P2 size (3.35 M). Both should be verified before the numbers are cited.
- **Runs not yet completed:** `v8n_p2_raw`, `awd_rawraw`, `e2_simam`, `light_simam_raw_wx`, the WIoU v3 replication (`*_wiou`) and the 300-epoch headline protocol (`*_300`). The paper's WIoU v3 result (67.7 mAP50) is therefore not compared.
- **Latency** is network-only GPU time; CPU time with 4 threads is a rough edge proxy. No real edge-device measurement was made.

## Qualitative results

Green boxes are ground truth and red boxes are predictions (confidence ≥ 0.25). Labels: P person, C car, B bus, T truck, K bicycle/motorcycle.

![Detections per weather type for each model](assets/qualitative_detections.png)

## Citation

If you use this work, please cite the original AWD-YOLO paper as well as this repository:

```bibtex
@misc{awdyolo_controlled_study,
  title  = {Is the Second Backbone Necessary? A Controlled Study of AWD-YOLO on DAWN},
  author = {Fatima, Minahil and Sakhawat, Hamna},
  year   = {2026},
  note   = {FAST NUCES Islamabad. GitHub repository}
}
```

## Acknowledgements

- Yuan et al., AWD-YOLO, *Scientific Reports* 16:338, the model studied here.
- The DAWN dataset authors.
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics).
- SimAM (Yang et al., 2021), ECA-Net (Wang et al., 2020), Coordinate Attention (Hou et al., 2021).
