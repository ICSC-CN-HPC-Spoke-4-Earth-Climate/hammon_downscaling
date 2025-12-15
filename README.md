<div align="center">

# HaMMon

**Deep Learning-Based Weather Downscaling with Latent Diffusion Models**

<a href="https://pytorch.org/get-started/locally/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch_2.5+-ee4c2c?logo=pytorch&logoColor=white"></a>
<a href="https://pytorchlightning.ai/"><img alt="Lightning" src="https://img.shields.io/badge/-Lightning_2.4+-792ee5?logo=pytorchlightning&logoColor=white"></a>
<a href="https://hydra.cc/"><img alt="Config: Hydra" src="https://img.shields.io/badge/Config-Hydra_1.3-89b8cd"></a>
<a href="https://github.com/ashleve/lightning-hydra-template"><img alt="Template" src="https://img.shields.io/badge/-Lightning--Hydra--Template-017F2F?style=flat&logo=github&labelColor=gray"></a>

</div>

## Overview

As part of the HaMMon project we developed a deep learning system that uses **Latent Diffusion Models (LDM)** to downscale low-resolution seasonal weather forecasts into high-resolution climate data. The project converts 64km-resolution predictors from 40-member-ensemble forecasts from the CMCC climate model (SPS35) to 8km-resolution 40-member-ensemble 6 hourly precipitation and 2-m temperature minima and maxima. Target data are aligned with the MSWX observational dataset, over Italy. Two models were trained independently, one targeting precipitation and one targeting minimum and maximum temperatures.

The code is based on [DiffScaler](https://github.com/DSIP-FBK/DiffScaler) model. For details, see [Tomasi et al. (2025)](https://doi.org/10.5194/gmd-18-2051-2025), *Geosci. Model Dev., 18, 2051–2078*. Adjustments were made to the original code to enable its application to our dataset, which differs in structure and content from the dataset used by the authors.

### Key Features

- **Latent Diffusion Models**: State-of-the-art generative modeling for weather downscaling
- **AFNO Context Encoding**: Adaptive Fourier Neural Operators for efficient weather pattern recognition
- **Lead Time Conditioning**: FiLM-based conditioning on forecast horizon (0-122 days)
- **Multi-Variable Support**: Targets precipitation and temperature (max/min)
- **Uncertainty Quantification**: Generates multiple realizations via diffusion sampling
- **Efficient Data Pipeline**: Zarr-based storage for handling large climate datasets

## Table of Contents

- [Installation](#installation)
- [Project Structure](#project-structure)
- [Data](#data)
- [Usage](#usage)
  - [Data Preparation](#1-data-preparation)
  - [Training](#2-training)
  - [Inference](#3-inference)
- [Configuration](#configuration)
- [Acknowledgments](#acknowledgments)


## Installation

### Requirements

- Python 3.12.3+
- PyTorch 2.5+
- CUDA-compatible GPU (recommended)

### Setup

```bash
# Clone the repository
git clone <repository-url> hammon_seasonal_downscaling
cd hammon_seasonal_downscaling

# [OPTIONAL] Create environment
uv sync
```

## Project Structure

```
hammon/
├── configs/              # Hydra configuration files
│   ├── model/           # Model architectures (ldm, ae, unet)
│   ├── data/            # Dataset configurations
│   ├── experiment/      # Experiment setups
│   ├── trainer/         # Training configurations
│   ├── callbacks/       # Callback configurations
│   ├── logger/          # Logger configurations
│   ├── train.yaml       # Main training config
│   └── eval.yaml        # Main evaluation config
├── src/                 # Main source code
│   ├── models/          # Neural network architectures
│   │   ├── components/  # Model components (AFNO, U-Net, etc.)
│   │   ├── ae_module.py        # Autoencoder module
│   │   ├── ldm_module.py       # Latent diffusion module
│   │   └── unet_module.py      # U-Net regression module
│   ├── data/            # Data loading and preprocessing
│   ├── utils/           # Helper utilities
│   ├── train.py         # Training script
│   └── eval.py          # Evaluation script
├── scripts/             # Data preprocessing scripts
│   ├── sps35_zarr_converter.py
│   └── mswx_zarr_converter.py
├── utils/               # Inference and plotting utilities
│   ├── inference_ldm_to_nc.py     # Legacy inference script
│   └── inference_ldm_direct.py    # Direct inference script (recommended)
├── data/                # Data storage (Zarr, NetCDF, metadata)
├── requirements.txt     # Python dependencies
└── README.md
```

## Data

### Input Data Sources

**SPS35 (Seasonal Prediction System 35)**
- Low-resolution (64km) seasonal forecasts from CMCC climate model
- 40 ensemble members with up to 4 month leadtimes
- Spatial domain: Italy (EPSG:3035 projection)
- Selected Predictors:
  - `mslp`
  - `ssrd`
  - `sst`
  - `t2m`
  - `u10`
  - `v10`
  - `z_500, z_700, z_850`
  - `q_500, q_700, q_850`
  - `t_500, t_700, t_850`
  - `u_500, u_850`
  - `v_500, v_850`
- **Note**: a small sample of input data is available in `data/` for inference testing

**MSWX (Multi-Source Weather): Only for training**
- High-resolution (8km) observational data
- Variables:
    - precipitation (prec)
    - 2-m maximum temperature (tmax), 2-m minimum temperature (tmin)

**High resolution (8km) Static Variables**
- Digital Terrain Model (DTM)
- Land Cover Classes (LCC)
- **Note**: static data are available in `data/static_vars/` for inference testing

### Data Format

- **Zarr compressed stores** for efficient I/O and parallel access
- **Metadata CSV files** for train/validation/test splits
- **Spatial crops** of 256x256 pixels for training, domain-size independent inference
- **NetCDF output** files for inference results


## Usage

### 1. Data Preparation

Convert raw NetCDF files to Zarr format:

```bash
# Convert SPS35 forecasts
python scripts/sps35_zarr_converter.py

# Convert MSWX observations (needed for training)
python scripts/mswx_zarr_converter.py
```

**Note**: the scripts were written for one time conversion so the path to datasets should be adjusted manually inside the scripts.

### 2. Training

The following examples refer to the precipitation model (*_prec*) but correspondent configs are available for min/max temperature (*_temp*).

**Train the autoencoder:**

```bash
python src/train.py experiment=ae_leonardo_prec
```

**Train the latent diffusion model:**

```bash
python src/train.py experiment=ldm_leonardo_prec
```

**Override specific parameters:**

```bash
python src/train.py experiment=ldm_leonardo_prec \
  trainer.max_epochs=100 \
  data.batch_size=16 \
  model.optimizer.lr=1e-4
```

**Train on multiple GPUs:**

```bash
python src/train.py experiment=ldm_leonardo_prec \
  trainer=ddp \
  trainer.devices=4
```

### 3. Inference

Generate downscaled predictions as NetCDF files:

```bash
python utils/inference_ldm_direct.py \
  --lr-data /path/to/sps35.zarr \
  --metadata /path/to/metadata.csv \
  --stats-lr /path/to/stats_low_res.csv \
  --stats-hr /path/to/stats_high_res.csv \
  --ae-ckpt /path/to/ae.ckpt \
  --ldm-ckpt /path/to/ldm.ckpt \
  --targets tmax tmin \
  --seed 42 \
  --data-path ./data
```

**Key inference arguments:**
- `--lr-data`: Path to the low-resolution data zarr file (e.g., `sample_sps35.zarr`) **(required)**
- `--metadata`: Path to the metadata CSV file (e.g., `metadata_sample.csv`) **(required)**
- `--stats-lr`: Path to the low-resolution statistics CSV file (e.g., `stats_low_res.csv`) **(required)**
- `--stats-hr`: Path to the high-resolution statistics CSV file (e.g., `stats_high_res_mswx.csv`) **(required)**
- `--ae-ckpt`: Path to trained autoencoder checkpoint **(required)**
- `--ldm-ckpt`: Path to trained LDM checkpoint **(required)**
- `--targets`: Targets of downscaling (as list; either `prec`, or `tmax tmin`) **(required)**
- `--seed`: Seed for LDM, can be used to generate multiple ensemble members (default: 42)
- `--data-path`: Path to directory containing static variables and grid files (default: `./data`)

**Trained model checkpoints:**
- model checkpoints are available for the partners of the project on the INFN HaMMon platform (`https://s3.hpccloud.lngs.infn.it`) at the downscaling bucket `downscaling/model_checkpoints/{$}_{*}.ckpt` - where $ is either `ae` or `ldm` and * is either `prec` or `temp`.

**Sample dataset for inference:**
- Low-resolution data: `data/sample_sps35.zarr`
- Metadata: `data/metadata_sample.csv`
- Low-res statistics: `data/stats_low_res.csv`
- High-res statistics: `data/stats_high_res_mswx.csv`
- Static variables: `data/static_vars/`
- Grid files: `data/hammon_8km_high_res_grid_EPSG3035.tif`, `data/hammon_target_domain.tif`

**Example with sample data:**
```bash
python utils/inference_ldm_direct.py \
  --lr-data ./data/sample_sps35.zarr \
  --metadata ./data/metadata_sample.csv \
  --stats-lr ./data/stats_low_res.csv \
  --stats-hr ./data/stats_high_res_mswx.csv \
  --ae-ckpt /path/to/ae_temp.ckpt \
  --ldm-ckpt /path/to/ldm_temp.ckpt \
  --targets tmax tmin \
  --seed 42
```


## Configuration

The project uses **Hydra** for hierarchical configuration management. All configs are in the `configs/` directory.

### Main Configurations

- `train.yaml`: Training pipeline configuration

### Composable Configs

- **Data** (`configs/data/`): Batch size, variables, data paths
- **Model** (`configs/model/`): Architecture, hyperparameters
  - `ldm.yaml`: Latent diffusion model
  - `ae.yaml`: Autoencoder
- **Trainer** (`configs/trainer/`): GPUs, epochs, precision
- **Callbacks** (`configs/callbacks/`): Checkpointing, early stopping
- **Logger** (`configs/logger/`): TensorBoard, WandB, MLflow

### Experiment Configurations

Predefined experiment setups in `configs/experiment/`:
- `ldm_leonardo_prec.yaml`: Precipitation downscaling
- `ldm_leonardo_temp.yaml`: Temperature downscaling
- `ae_leonardo_prec.yaml`: Autoencoder training for precipitation downscaling
- `ae_leonardo_temp.yanl`: Autoencoder training for temperature downscaling


## Acknowledgments

This project is built on the [Lightning-Hydra-Template](https://github.com/ashleve/lightning-hydra-template) framework, providing a robust and reproducible structure for deep learning research.
