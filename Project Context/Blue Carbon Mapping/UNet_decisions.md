---
date: 2026-11-27
tags: [blue-carbon, unet, decisions]
---

# U-Net stage: decisions

Planned on 2026-11-27. **Build started 2026-11-27:** steps 1 (`Project.md`), 2 (model folders) and 3 (tiles and package, see [[Processing]] section 9) done. See [[Context]], [[Processing]], [[Log]].

## Decided
- Training runs on **Kaggle**; tiles are cut and results evaluated on the laptop.
- Settings are chosen from **4 trials** on the tuning fold.
- **5 members** per model.
- **Encoder (changed 2026-11-27, replaces ResNet-34; `Project.md` updated 2026-11-27):** plain U-Net encoder as in Dong et al. (2023), Figure 4, for **both** U-Nets: 4 levels (64, 128, 256, 512), two 3x3 conv + batch norm + ReLU per level, 2x2 max pooling; 2x2 up-convolution in the decoder; our input stays 21 x 128 x 128.
- **Attention gate (Dong et al., Equations 4-6, Figure 5):** additive gate on all 3 skips, gating signal = deeper decoder features before upsampling, 1x1 convs, ReLU, 1x1 conv, sigmoid, multiply, then concatenate. Not stated in the paper, so chosen here: skip features reduced with stride 2 and weights upsampled (after Oktay et al.); inner channels = half the skip channels.
- **UNet++** is written for this project (the library version expects its own encoders).
- **UNet++ deep supervision (decided 2026-11-27, no on/off test):** incorporated, after Zhou et al. (UNet++, arXiv 1912.05074): outputs on the three top-row nodes X(0,1), X(0,2), X(0,3) are trained. Replaces the earlier recommendation of a single output. Attention U-Net stays as in Dong et al. (single output).
- **Folders:**
  - `Data Preparation/code/processing/tiles/`: cut and package tiles
  - `Model Analysis/models/`: helpers (`train.py`, `check_models.py` for RF and XGBoost; `collect_runs.py`, `bundle_code.py`, `check_unets.py`, `kaggle_run.ipynb` for the U-Nets)
  - `Model Analysis/models/baseline/{rf,xgb}/` and `models/unets/` (`unet_*.py`, `unet.yaml`, `attention_unet/`, `nested_unet/`); run as `python models/baseline/rf/rf.py main` (folders regrouped 2026-12-05)

- **A. Spatial check:** full design, every member trained on all 5 spatial folds (50 U-Net trainings); order: member 1 on all folds first, then member 2, and so on. Runs stopped early must be reported as using fewer members.
- **C.** Spatial training includes random-split test cells, as for the baselines (to be recorded in `Project.md`).
- **D.** U-Net cross-validation scores are optimistic (fold both stops and scores a member); compare models on the test set.
- **E.** 7 biomass classes from training cells only; class loss on the cell's window average; biomass standardised for the Huber loss.
- **F. (changed 2026-11-27)** Learning rate 1e-3 / 3e-4 and class-loss weight 0.2 / 0.5; **each U-Net takes its own best setting** (replaces the shared choice), so learning rate and loss weighting may differ between them.
- **G.** Batch 32, early-stopping patience 20, maximum 150 epochs (final after the trial run).
- **I.** Missing pixels filled with the training mean.
- **J.** Declared comparisons: each U-Net vs RF, XGBoost, null, and each other.

- **B. Stopping cells:** main run = random folds (`cv_folds.csv`); spatial run = sub-folds of whole 10 km blocks. Report that spatial and main scores differ in both test areas and stopping rule.
- **H. Tiles:** 128 x 128, half overlap (stride 64), stored as 64 x 64 blocks; a cell counts only where its whole 3 x 3 window is inside a tile, weighted 1/n over n tiles; predictions blend overlapping tiles.
- **Defaults:** no test-time augmentation; no clipping of negative predictions in training or evaluation (decide at mapping).

- **K.** Same loss function on every output; deep supervision is recorded as part of the UNet++ design; attention U-Net unchanged.
- **L.** UNet++ loss = equal average of the full loss on the three outputs.
- **M.** UNet++ prediction = final output X(0,3) only.

## Details taken from the plan (written into `Project.md`)
- Class bins: 6 equal-count bins below the 90th percentile plus one dense bin (main run edges, Mg/ha: about 115, 138, 172, 218, 279, 397); class probabilities averaged over the cell window.
- Class edges and biomass mean/sd: split `train` cells (main and tuning; mean 223.3, sd 131.5); the fold's training cells (spatial). All details in this list confirmed by the user 2026-11-27.
- Scheduler: reduce-on-plateau.
- Tuning: one seed; fold 0 of `tuning_folds.csv` stops and scores each trial; report that RF/XGBoost had larger grids.
- Spatial models never contribute to random-split results; no model or setting is chosen from spatial or test scores.

## Open
None.

## Decided during the build (2026-11-27)
- **N. Blending:** weighted average, sin^2 weights per axis (chosen by the user over a plain average).
- Attention gate: skip features are averaged over 2 x 2 pixels, then a 1 x 1 convolution (keeps every pixel and Dong's 1 x 1 convolutions).
- Training weights are normalised per batch. He-normal initialisation. Scheduler: factor 0.5, patience 8 (`unet.yaml`).

Build steps 4 (code), 5 (checks, review) and 6 (laptop trial) done 2026-11-27. Kaggle speed test, tune and main done for the attention U-Net 2026-12-05. Next: spatial (5 x 5).

Time estimate (plain encoder): about 95 GPU hours at laptop speed, about 48 Kaggle session hours if each of its two GPUs matched the laptop. Rough; Kaggle speed unmeasured.

**Throwaway speed test (laptop RTX 4050, random data, batch 16, training step only):** plain attention U-Net 8.0 M parameters, 9.5 G multiply-adds per tile, 153 tiles/s, 1.0 GB; plain UNet++ 8.8 M, 17.6 G, 97 tiles/s, 1.7 GB. (ResNet-34 versions: about 25 M parameters, 2.2 / 4.8 G.) Data loading and validation excluded; Kaggle speed not measured.
