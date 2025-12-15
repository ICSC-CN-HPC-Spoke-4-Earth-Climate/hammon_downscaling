"""
Direct inference script for LDM downscaling without dataloader.
Loads only low-resolution predictors and static variables directly from zarr files.
"""

import argparse
import json
import multiprocessing
import os
from collections import defaultdict
import sys

import lightning as L
import numpy as np
import pandas as pd
import rasterio
import rioxarray
import torch
import xarray as xr
import zarr
from tqdm import tqdm

sys.path.append(".")  # Adjust this path accordingly
from src.models.ae_module import AutoencoderKL, EncoderLRES
from src.models.components.ae import SimpleConvDecoder, SimpleConvEncoder
from src.models.components.ldm.conditioner import AFNOConditionerNetCascade
from src.models.components.ldm.denoiser import DDIMSampler, UNetModel
from src.models.ldm_module import LatentDiffusion
from utils.inference_utils import get_model_output

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def dbz_to_rainfall(dBZ, a=200.0, b=1.6, cutoff=0.04):
    """Convert reflectivity (dBZ) to rainfall rate."""
    rr = np.power(10, (dBZ - 10 * np.log10(a)) / (10 * b))
    rr[rr < cutoff] = 0
    return rr


def load_static_data(data_path, static_vars):
    """Load static variables (DTM, land cover, coordinates) from zarr."""
    print("Loading static variables...")
    static_zarr = xr.open_zarr(
        os.path.join(data_path, "static_vars/hammon_static_vars.zarr")
    )

    # Filter to desired variables
    drop_vars = list(set(static_zarr.keys()) - set(static_vars))
    static_zarr = static_zarr.drop_vars(drop_vars)

    # Convert to tensor
    static_data = torch.as_tensor(
        static_zarr.to_array().to_numpy(), dtype=torch.float32
    ).squeeze()

    return static_data[None, :, :, :]


def load_low_res_data(lr_zarr, observation_date, leadtime, target_vars, var_map, stats):
    """
    Load low-resolution predictor data from zarr.

    Args:
        lr_zarr: Opened zarr group
        observation_date: Date string (format: YYYYMMDD)
        leadtime: Lead time in days
        target_vars: List of variable names to load
        var_map: Dictionary mapping variable names to indices
        stats: DataFrame with normalization statistics

    Returns:
        torch.Tensor of shape (num_vars, height, width)
    """
    # Load data for all ensemble members
    low_res_data = lr_zarr[observation_date]["data"][leadtime, :]

    # Select only the target variables
    target_indices = [var_map[var] for var in target_vars]
    low_res_data = low_res_data[:, target_indices]

    # Normalize using pre-computed statistics
    mean = stats["mean"].to_numpy()[target_indices][
        np.newaxis, :, np.newaxis, np.newaxis
    ]
    std = stats["std"].to_numpy()[target_indices][np.newaxis, :, np.newaxis, np.newaxis]
    low_res_data = (low_res_data - mean) / std

    # Handle special cases for NaN values
    if "sd" in target_vars:
        sd_loc = target_indices.index(var_map["sd"])
        low_res_data[sd_loc] = np.nan_to_num(low_res_data[sd_loc], nan=0)

    if "sst" in target_vars:
        sst_loc = target_indices.index(var_map["sst"])
        low_res_data[sst_loc] = np.nan_to_num(low_res_data[sst_loc], nan=-11)

    low_res_data = np.reshape(
        low_res_data,
        (
            low_res_data.shape[0] * low_res_data.shape[1],
            low_res_data.shape[2],
            low_res_data.shape[3],
        ),
    )
    low_res_data = low_res_data[np.newaxis, :, :, :]

    return torch.as_tensor(low_res_data, dtype=torch.float32)


def main(
    lr_data_path,
    metadata_path,
    stats_lr_path,
    stats_hr_path,
    data_path,
    ae_checkpoint,
    ldm_checkpoint,
    targets,
    seed: int = 42,
):
    # Define static variables
    static_vars = [
        "dtm",
        "lcc_111",
        "lcc_114",
        "lcc_115",
        "lcc_116",
        "lcc_121",
        "lcc_125",
        "lcc_126",
        "lcc_20",
        "lcc_200",
        "lcc_30",
        "lcc_40",
        "lcc_50",
        "lcc_60",
        "lcc_70",
        "lcc_80",
        "lcc_90",
        "x_3035",
        "y_3035",
    ]

    # Define target variables
    target_vars_low_res = [
        "mslp",
        "q_70000.0",
        "q_92500.0",
        "ssrd",
        "t2m",
        "t_70000.0",
        "t_92500.0",
        "z_50000.0",
        "z_85000.0",
    ]
    target_channels = len(targets)

    # ---------------------------
    # LOAD TRAINED MODEL
    # ---------------------------
    print("Loading LDM model...")
    ldm_model = LatentDiffusion.load_from_checkpoint(
        ldm_checkpoint,
        denoiser=UNetModel(
            in_channels=32 * target_channels,
            model_channels=256,
            out_channels=32 * target_channels,
            num_res_blocks=2,
            attention_resolutions=[1, 2],
            dims=2,
            channel_mult=[1, 2, 4],
            num_heads=8,
            context_ch=[256, 512, 1024],
        ),
        autoencoder=AutoencoderKL(
            encoder=SimpleConvEncoder(in_dim=target_channels, levels=3),
            decoder=SimpleConvDecoder(in_dim=target_channels, levels=3),
            ae_flag="hres",
            base_learning_rate=0.001,
        ),
        context_encoder=AFNOConditionerNetCascade(
            autoencoder=[
                AutoencoderKL(
                    encoder=SimpleConvEncoder(in_dim=19, levels=3, ch_mult=2),
                    decoder=None,
                    base_learning_rate=0.001,
                ),
                EncoderLRES(encoded_channels=720),
            ],
            train_autoenc=False,
            cascade_depth=3,
            embed_dim=[128, 128],
            analysis_depth=[4, 4],
            afno_fusion=True,
            input_size_ratios=[1, 1],
            embed_dim_out=256,
            forecast_steps=123,
            num_feature_maps=360,
            mlp_hidden_dim=256,
            embed_lead_time=[False, True],
            resnet_leadtime=True,
        ),
        ae_load_state_file=ae_checkpoint,
        parameterization="v",
    ).eval()

    sampler = DDIMSampler(ldm_model)
    denoising_steps = 100

    # ---------------------------
    # LOAD DATA SOURCES
    # ---------------------------
    print("Opening data sources...")
    zarr.consolidate_metadata(lr_data_path)
    lr_zarr = zarr.open_consolidated(lr_data_path)

    # Load variable mapping
    with open(os.path.join(lr_data_path, ".vars")) as f:
        var_map = json.load(f)

    # Load normalization statistics
    stats = pd.read_csv(stats_lr_path)

    # Load static data once (same for all samples)
    static_data = load_static_data(data_path, static_vars)

    # Load metadata for inference
    metadata = pd.read_csv(metadata_path, dtype={"observation_date": str})

    # Filter to test set and remove duplicates (reduce_ens equivalent)
    metadata = metadata[metadata["dataset"] == "test"]
    metadata = (
        metadata.drop(columns=["ens_member"])
        .drop_duplicates(subset=["hr_date", "leadtime"])
        .reset_index(drop=True)
    )

    print(f"Total samples to process: {len(metadata)}")

    # ---------------------------
    # INFERENCE LOOP
    # ---------------------------
    output = defaultdict(list)
    L.seed_everything(seed, workers=True)

    for idx in tqdm(range(len(metadata)), desc="Running inference"):
        row = metadata.iloc[idx]
        observation_date = row["observation_date"]
        leadtime = row["leadtime"]
        hr_date = row["hr_date"]

        # Load low-resolution data
        low_res = load_low_res_data(
            lr_zarr, observation_date, leadtime, target_vars_low_res, var_map, stats
        )

        # Apply spatial crops (adjust as needed for your data)
        low_res_cropped = low_res[:, :, :36, 1:37]
        static_cropped = static_data[:, :, :288, 8:296]
        leadtime_tensor = torch.tensor([leadtime], dtype=torch.long)
        dummy_high_res = torch.zeros(
            1, len(targets), static_cropped.shape[-2], static_cropped.shape[-1]
        )

        # Run inference
        # model_output = run_ldm_inference(
        #     ldm_model, sampler, low_res_cropped,
        #     static_cropped, leadtime, denoising_steps
        # )

        model_output, ts_ns = get_model_output(
            "ldm",
            ldm_model,
            [low_res_cropped, dummy_high_res, static_cropped, hr_date, leadtime_tensor],
            sampler=sampler,
            num_diffusion_iters=denoising_steps,
        )

        # Store output
        date_key = pd.to_datetime(hr_date, format="%Y-%m-%d")
        output[date_key].append(model_output.cpu().numpy())

    # ---------------------------
    # POST-PROCESS AND SAVE
    # ---------------------------
    print("Post-processing outputs...")

    # Load high-res statistics for denormalization
    hr_stats = pd.read_csv(stats_hr_path)

    # Concatenate outputs
    for key, value in output.items():
        output[key] = np.concatenate(value, axis=0)

    # Sort by timestamp
    timestamps = []
    data = []
    for key in sorted(output):
        timestamps.append(key)
        data.append(output[key])
    data = np.stack(data, axis=0)

    # Setup output template
    example = xr.open_dataset(
        os.path.join(data_path, "hammon_8km_high_res_grid_EPSG3035.tif"),
        mask_and_scale=False,
        drop_variables=["band_data", "band"],
    )
    example["x"] = example["x"][8:296]
    example = example.assign_coords({"time": timestamps})

    # Denormalize and add to dataset
    for inx, var in enumerate(targets):
        mean = hr_stats[hr_stats["var"] == var]["mean"].values.item()
        std = hr_stats[hr_stats["var"] == var]["std"].values.item()
        data[:, :, inx] = data[:, :, inx] * std + mean

        # Convert precipitation from dBZ to mm/day
        if var == "prec":
            data[:, :, inx] = dbz_to_rainfall(data[:, :, inx]) * 24

        example[var] = (("time", "ens", "y", "x"), data[:, :, inx])

    # Reproject and save
    print("Reprojecting and saving to NetCDF...")
    grid = rioxarray.open_rasterio(os.path.join(data_path, "hammon_target_domain.tif"))

    # Create output dataset
    ds = example[targets[0]][0].rio.reproject_match(
        grid, resampling=rasterio.enums.Resampling.nearest
    )
    ds = ds.expand_dims(dim={"time": timestamps}, axis=0).copy()
    ds = ds.to_dataset(promote_attrs=True)
    ds = ds.assign_coords({"ens": np.arange(seed - 41, seed - 40)})

    for var in targets:
        ds[var] = (
            ("time", "ens", "y", "x"),
            np.zeros((len(ds["time"]), len(ds["ens"]), len(ds["y"]), len(ds["x"]))),
        )
        for i in range(len(timestamps)):
            ds[var][i, :, :, :] = example[var][i].rio.reproject_match(
                grid, resampling=rasterio.enums.Resampling.nearest
            )

    # Set data types and encoding
    for var in targets:
        ds[var] = ds[var].astype("float32")
        ds[var].attrs = {}

    ds["x"] = ds.x.astype("float32")
    ds["y"] = ds.y.astype("float32")
    ds["ens"] = ds.ens.astype("int32")

    enc = {
        var: {
            "_FillValue": -999.0,
            "dtype": "float32",
            "zlib": True,
            "complevel": 9,
        }
        for var in targets
    }
    enc["time"] = {"_FillValue": None}
    enc["x"] = {"_FillValue": None}
    enc["y"] = {"_FillValue": None}

    output_path = os.path.join(
        data_path, f"hammon_seasonal_inference_direct_seed_{seed}.nc"
    )
    ds.to_netcdf(output_path, encoding=enc)
    print(f"Saved output to {output_path}")


if __name__ == "__main__":
    multiprocessing.freeze_support()

    parser = argparse.ArgumentParser(
        description="Direct LDM Inference without DataLoader"
    )

    parser.add_argument(
        "-s",
        "--seed",
        type=int,
        default=42,
        help="Seed for random number generation",
    )

    parser.add_argument(
        "-d",
        "--data-path",
        type=str,
        default="./data",
        help="Path to the data directory (for static vars and grid files)",
    )

    parser.add_argument(
        "--lr-data",
        type=str,
        required=True,
        help="Path to the low-resolution data zarr file (e.g., sample_sps35.zarr)",
    )

    parser.add_argument(
        "--metadata",
        type=str,
        required=True,
        help="Path to the metadata CSV file (e.g., metadata_sample.csv)",
    )

    parser.add_argument(
        "--stats-lr",
        type=str,
        required=True,
        help="Path to the low-resolution statistics CSV file (e.g., stats_low_res.csv)",
    )

    parser.add_argument(
        "--stats-hr",
        type=str,
        required=True,
        help="Path to the high-resolution statistics CSV file (e.g., stats_high_res_mswx.csv)",
    )

    parser.add_argument(
        "--ae-ckpt",
        type=str,
        required=True,
        help="Path to the autoencoder checkpoint",
    )

    parser.add_argument(
        "--ldm-ckpt",
        type=str,
        required=True,
        help="Path to the latent diffusion model checkpoint",
    )

    parser.add_argument(
        "--targets",
        type=str,
        nargs="+",
        required=True,
        help="List of target variables to predict (e.g., prec tmax tmin)",
    )

    args = parser.parse_args()
    main(
        args.lr_data,
        args.metadata,
        args.stats_lr,
        args.stats_hr,
        args.data_path,
        args.ae_ckpt,
        args.ldm_ckpt,
        args.targets,
        args.seed,
    )
