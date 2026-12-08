# Outformer

**A transformer-based approach for measuring outdoor time from wrist-worn sensors at population scales**

This repository contains the code for training and deploying Outformer, a multi-modal transformer model that estimates outdoor time from wrist-worn Axivity AX3 sensor data (light, temperature, and acceleration).

![Light-based outdoor prediction](method_overview.png)

## Overview

Time outdoors has important health implications, but has not been accurately measured at large scales. Outformer enables outdoor time estimation in over 100,000 UK Biobank participants using wrist-worn wearable data.

**Key results:**
- Median Cohen's κ of **0.75** (Q1-Q3: 0.58-0.87) on held-out participants from the training population (CAPTURE24)
- Median Cohen's κ of **0.59** (Q1-Q3: 0.44-0.69) on an independent elderly population (ELSA validation study)
- Substantially outperforms univariate light-based approaches (κ of 0.33 and 0.16 respectively)

## Installation

**System requirement:** Java is required by `actipy` to read `.cwa` files.
```bash
brew install openjdk   # then follow the PATH instructions printed by brew
```

Clone the repository, then install the dependencies and the `outdoorlight` package (editable) from the repository root:
```bash
pip install -r requirements.txt
```

Or with [uv](https://github.com/astral-sh/uv):
```bash
uv sync
```

## Running Inference

The pretrained model checkpoint is hosted on [HuggingFace](https://huggingface.co/eleanorwiesler/outformer) and downloaded automatically on first run.

### Command line

```bash
python run_outformer.py path/to/file.cwa
```

Multiple files:
```bash
python run_outformer.py file1.cwa file2.cwa --output-dir predictions
```

With a local checkpoint:
```bash
python run_outformer.py path/to/file.cwa --ckpt path/to/outformer.ckpt
```

### Jupyter notebook

Open `run_outformer.ipynb` and set the path(s) to your `.cwa` file(s) in the configuration cell. The notebook walks through inference, result inspection, and visualization of outdoor time.

## Output

Each processed file produces two outputs in the output directory:

- `{filename}_outdoor_events.csv` — timestamped outdoor/indoor events with columns `start_time`, `end_times`, `outdoor_label` (1 = outdoor, 0 = indoor)
- `{filename}_outdoor_summary.json` — summary statistics (device info, light/temperature stats)

## Repository Structure

```
run_outformer.py          # CLI entry point for inference
run_outformer.ipynb       # Jupyter notebook for inference and visualization
pyproject.toml            # Package metadata and dependencies
requirements.txt          # Python dependencies (pip)
configs/
  infer.yaml              # Inference config
  train_val.yaml          # Single train/validation split
  cross_val.yaml          # k-fold cross-validation
  predict.yaml            # Final training + test-set evaluation
  scaling.yaml            # Scaling experiment (W&B sweep)
  sweep_*.yaml            # Hyperparameter sweeps (W&B)
  data/                   # Data processing configs (windowing, resampling, features)
  model/                  # Model configs (Outformer variants and baselines)
  sweep/, scaling/        # Sweep search spaces
src/outdoorlight/
  infer.py                # Inference pipeline (loads CWA -> runs model -> saves output)
  prep_light_dataset.py   # CWA loading, label alignment, windowing and features
  features.py             # Accelerometer and time features
  sslnet.py               # Self-supervised accelerometer embeddings (OxWearables SSL)
  vlm_labelling.py        # BLIP-2 indoor/outdoor labelling of wearable camera images
  vlm_label_validation.py # Processes manual annotations; compares them with BLIP-2 labels
  train_val.py            # Train/validation runs (all models)
  cross_val.py            # Cross-validation runs
  predict.py              # Final training and evaluation on held-out and external data
  scaling.py              # Scaling experiment
  sweep_*.py              # Hyperparameter sweeps
  metrics.py, summary.py, utils.py, constants.py
  models/
    outformer.py          # Outformer model (PyTorch Lightning)
    rf.py, logistic.py, kmeans.py  # Baselines
    smoothing.py          # Prediction smoothing
```

## Training

Inference only needs the released checkpoint. The steps below describe how the models in the paper were trained and evaluated.

### Data

Training uses wrist-worn Axivity AX3 recordings with light and temperature, labelled indoor/outdoor from time-matched wearable camera images:

- **CAPTURE-24**: training (dev) and held-out test participants.
- **ELSA** validation sub-study: external evaluation population.

The raw sensor files, camera images and annotations used for training are not publicly available. Please contact the authors about access.

The files the pipeline reads are listed below. Paths are set in `src/outdoorlight/constants.py`, relative to the repository root:

```
data/
  c24_cwa/                         # CAPTURE-24 AX3 recordings
  elsa_cwa/                        # ELSA AX3 recordings (*.CWA.gz)
annotations/
  c24_blip2_annotations.pkl        # BLIP-2 labels: CAPTURE-24 dev participants (training)
  c24_manual_annotations.pkl       # manual labels: CAPTURE-24 test participants
  elsa_manual_annotations.pkl      # manual labels: ELSA test participants
  elsa_blip2_annotations.pkl       # BLIP-2 labels: remaining ELSA participants
  elsa_Question_Was_this_im.pkl    # BLIP-2 in-vehicle flags, used to set in-vehicle ELSA images to indoor
```

**Labels and splits.** Participants with manual annotations form the **test** set and use the manual labels. All other labelled participants form the **dev** set and use BLIP-2 labels. Models are trained on CAPTURE-24 dev participants only. The ELSA files are needed because `predict.py` also evaluates on ELSA, and the scaling experiment trains on both populations.

**Regenerating the labels.** The BLIP-2 files are created by `vlm_labelling.py` from tables of camera image paths and timestamps (`data/{c24,elsa}_wearable_camera.pkl`). The vehicle file is created with a second prompt asking whether the image was taken in a vehicle. The manual `.pkl` files are created by `vlm_label_validation.py` from the per-participant annotation CSVs (`annotations/c24_manual_annotations/P*.csv`, `annotations/elsa_manual_annotations/*/Outdoor.csv`). Processed datasets are cached automatically in `data/processed/`.

### Pipeline

Scripts are configured with [Hydra](https://hydra.cc): choose configs with `data=<configs/data/...>` and `model=<configs/model/...>`, and override any value with `key=value`.

1. **Label camera images with BLIP-2** (GPU):
   ```bash
   python src/outdoorlight/vlm_labelling.py --dataset c24
   python src/outdoorlight/vlm_labelling.py --dataset elsa
   ```
2. **Process manual annotations** (also reports BLIP-2 vs manual agreement):
   ```bash
   python src/outdoorlight/vlm_label_validation.py
   ```
3. **Development runs** on the CAPTURE-24 dev set (participant-level train/validation split). Data processing runs automatically and is cached in `data/processed/`:
   ```bash
   # light-only logistic regression baseline (default)
   python src/outdoorlight/train_val.py
   # random forest on scalar features
   python src/outdoorlight/train_val.py data=c24_light model=rf \
     '+model.feats=[norm_log1_light,norm_temp,cartesian_time,acc_feats]'
   # Outformer
   python src/outdoorlight/train_val.py data=c24_5min_1min model=bestformer_small \
     data.device=cuda:0 model.accelerator=gpu
   ```
   `cross_val.py` runs k-fold cross-validation with the same options.
4. **Final training and evaluation** on the CAPTURE-24 test set and the ELSA population:
   ```bash
   python src/outdoorlight/predict.py data.device=cuda:0 model.accelerator=gpu
   ```
   Metrics, predictions and the model checkpoint are written to `predict/<date>/<time>/`.

Hyperparameter sweeps (`sweep_train_val.py`, `sweep_cross_val.py`) and the scaling experiment (`scaling.py`) require [Weights & Biases](https://wandb.ai). For other scripts, logging is off by default; enable it with `disable_log=false`.

Model inputs depend on the data config: the baselines need one scalar value per window (`configs/data/c24_light.yaml`), while the Outformer needs tokenised windows (`configs/data/c24_5min_*.yaml`). See the docstring of `process_capture24_light` in `src/outdoorlight/prep_light_dataset.py` for details.

## Authors

- **Abram Schönfeldt**\* — University of Oxford
- **Eleanor Wiesler**\* — Harvard University
- Shing Chan Chang — University of Oxford
- Laura Brocklebank — University of Oxford
- Ben Maylor — University of Oxford
- Ronald Clark — University of Oxford
- Aiden Doherty — University of Oxford (Corresponding author)

\*Equal contribution

## License

Copyright © 2026, University of Oxford. Released under an academic, non-commercial licence; see [LICENSE](LICENSE). For commercial use, contact Oxford University Innovation (enquiries@innovation.ox.ac.uk).
