# Top-band augmentation of AFM images of DNA

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Prakhar-Dutta/ASAP/blob/main/tutorials/dna-imaging/data-augmentation/DNA_topband_augmentation.ipynb)

`DNA_topband_augmentation.ipynb` shows how a conditional diffusion model,
given only the top band of a DNA molecule in an AFM image, draws whole
molecules that continue it. Draws that trace to one closed molecule are
kept as augmentations of the real molecule, and TopoStats measures their
contour lengths against the real one.

* **Part 1 — training data:** simulate 768.4 nm plasmids (with or without
  molecular dynamics), resample them onto rotated frames on the model grid
  (2 nm/px for the article's model), check every frame with the
  single-closed-molecule filter and write a dataset.
* **Part 2 — augmentation:** load the article's model (or train one with a
  Deeplay `Trainer`, fed by DeepTrack pipelines), check it on simulated
  molecules, then augment a molecule of a real scan and trace the
  augmentations with TopoStats.

## Contents

| Path | What it is |
|---|---|
| `DNA_topband_augmentation.ipynb` | the notebook |
| `topband_simulation_helpers.py` | Part 1 functions: bands, frames, dataset, real grains, figures |
| `topband_learning_helpers.py` | Part 2 functions and the Deeplay training application: DeepTrack pipeline, training, validation, sampling, real data, contour lengths |
| `checkpoints/diffusion/topband_ema.pt` | the article's model (EMA weights only, step 39,000 of 40,000) |
| `checkpoints/diffusion/training_history.json`, `provenance.json` | its training curves and what it is |
| `assets/reference-scenes/` | 12 validation and 4 test scenes of the article's simulated data |
| `setup_topband.py` | Colab/Kaggle set-up: downloads the files and installs the packages |
| `requirements.txt` | Python packages |

The notebook also uses `../common-helpers/` (shared simulation, diffusion
and segmentation code), `../segmentation/checkpoints/md_res_unet.pt` and
`../segmentation/configs/topostats_relaxed.yaml` (to trace the
augmentations) and `../common-assets/` (noise and the real Scan 55).

## Running

**Colab or Kaggle:** open the badge, choose a GPU runtime and run cell 0.

**Your own machine** (Python 3.10-3.12):

```bash
pip install torch
```

```bash
pip install -r requirements.txt
```

```bash
pip install openmm
```

```bash
python ../common-helpers/setup_topostats.py
```

OpenMM is needed only for the MD pathway of Part 1, and TopoStats only for
the contour lengths in section 16. Open the notebook from this folder;
all paths are relative to it.

## The article's model

The model was trained from scratch for 40,000 steps on 600 simulated
768.4 nm DNA scenes (16 rotations each; only frames whose molecule passes
the filter), with a random 10-90 % of each molecule observed and 0-60 nm
of empty space above it. The checkpoint with the lowest validation loss
(step 39,000) is provided. It never saw real data. On the article's eight
real relaxed plasmids at 40 % observed, 76 % of the accepted draws were
within ±100 nm of the real molecule's TopoStats contour length.

## Notes

* Draws are random numbers generated on the GPU, so the same seed gives
  the same draws only on the same kind of hardware.
* The contour lengths are measured with TopoStats 2.4.2 and two in-memory
  changes for the session: the PyTorch U-Net connection, and a splining
  check that wrongly rejects a point exactly one sampling interval away
  (the article's analyses ran with this fix). Nothing installed is
  modified.
* Choose molecules whose crop does not touch the scan border and that
  have no other DNA in their top band; otherwise no single-molecule draw
  can pass the filter.
* The model grid (`MODEL_NM_PER_PIXEL`, `CANVAS_PX`, section 1.2) defaults
  to the article model's 2 nm per pixel and 192 pixels; other values need
  a newly trained model.
* As in the article, the model sees only pixels inside the scan. In the
  figures, canvas pixels beyond a scan's edge show tiles of the scan's
  own background (`FILL_OUTSIDE_SCAN = True`); this changes no result.
