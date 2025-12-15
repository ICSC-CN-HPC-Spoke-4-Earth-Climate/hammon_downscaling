import sys

sys.path.append(".")  # Adjust this path accordingly

import argparse
import multiprocessing
import os
from collections import defaultdict

import lightning as L
import numpy as np
import pandas as pd
import rasterio
import rioxarray
import xarray as xr
from tqdm import tqdm

from src.data.hammon_datamodule import HammonDataModule
from src.models.ae_module import AutoencoderKL, EncoderLRES
from src.models.components.ae import SimpleConvDecoder, SimpleConvEncoder
from src.models.components.ldm.conditioner import AFNOConditionerNetCascade
from src.models.components.ldm.denoiser import DDIMSampler, UNetModel
from src.models.ldm_module import LatentDiffusion
from utils.inference_utils import get_model_output

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def dbz_to_rainfall(dBZ, a=200.0, b=1.6, cutoff=0.04):
    rr = np.power(10, (dBZ - 10 * np.log10(a)) / (10 * b))
    rr[rr < cutoff] = 0
    return rr


def main(data_path, ae_checkpoint, ldm_checkpoint, targets, seed: int = 42):
    # Define static variables (e.g. topography, land cover, coordinates)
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

    # Define target variables (high-resolution outputs and low-resolution predictors)
    target_vars = {"high_res": targets}
    target_vars["low_res"] = [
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
    target_channels = len(target_vars["high_res"])  # Number of output variables

    # ---------------------------
    # LOAD TRAINED MODEL
    # ---------------------------
    ckpt_ref_file = ldm_checkpoint
    ae_ckpt_ref_file = ae_checkpoint
    parameterization = "v"
    ae_flag = "hres"
    # unet_regr = unet_model
    ldm_model = LatentDiffusion.load_from_checkpoint(
        ckpt_ref_file,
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
            ae_flag=ae_flag,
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
            num_feature_maps=360,  # LR size
            mlp_hidden_dim=256,
            embed_lead_time=[False, True],
            resnet_leadtime=True,
        ),
        ae_load_state_file=ae_ckpt_ref_file,
        parameterization=parameterization,
    ).eval()

    # ---------------------------
    # SETUP DATA MODULE & DATALOADER
    # ---------------------------
    data_module_ldm = HammonDataModule(
        data_dir=data_path,
        hr_zarr_fn="mswx.zarr",
        lr_zarr_fn="sps35.zarr",
        metadata_file_name="metadata_mswx_seasonal_inference.csv",
        target_vars=target_vars,
        batch_size=1,
        num_workers=1,
        static_vars=static_vars,
        split=True,
        nn_lowres=False,
        reduce_ens=True,
    )
    data_module_ldm.setup()  # Prepare datasets/splits
    test_dataloader_ldm = data_module_ldm.test_dataloader()  # Get test loader
    test_iter_ldm = iter(
        test_dataloader_ldm
    )  # Create iterator to loop manually over batches

    nr_timesteps = len(test_dataloader_ldm)  # Total number of samples to process

    sampler = DDIMSampler(ldm_model)
    denoising_steps = 100
    # ---------------------------
    # SETUP TEMPLATE NC FILE
    # ---------------------------
    example = xr.open_zarr(
        os.path.join(data_path, "mswx.zarr"),
        mask_and_scale=False,
        drop_variables=["time", "prec", "tmax", "tmin"],
    )
    example["x"] = example["x"][8:296]
    example.rio.write_crs("EPSG:3035", inplace=True).rio.set_spatial_dims(
        x_dim="x",
        y_dim="y",
        inplace=True,
    ).rio.write_coordinate_system(inplace=True)

    # ---------------------------
    # INFERENCE LOOP: LDM PREDICTION
    # ---------------------------
    variables = target_vars["high_res"]

    timestamps = [
        pd.to_datetime(el[3][0], format="%Y-%m-%d") for el in test_dataloader_ldm
    ]
    output = defaultdict(list)
    L.seed_everything(seed, workers=True)
    test_iter_ldm = iter(test_dataloader_ldm)
    for idx_preds in tqdm(range(nr_timesteps)):
        el = next(test_iter_ldm)
        el[0] = el[0][:, :, :36, 1:37]
        el[1] = el[1][:, :, :288, 8:296]
        el[2] = el[2][:, :, :288, 8:296]
        # print(el[0].shape, el[1].shape, el[2].shape)
        model_output, ts_ns = get_model_output(
            "ldm",
            ldm_model,
            el,
            sampler=sampler,
            num_diffusion_iters=denoising_steps,
        )
        output[pd.to_datetime(el[3][0], format="%Y-%m-%d")].append(
            model_output.cpu().numpy()
        )

    # ---------------------------
    # DENORM AND CONSTRUCT XARRAY DATASET
    # ---------------------------
    stats = pd.read_csv(os.path.join(data_path, "stats_high_res_mswx.csv"))
    for key, value in output.items():
        output[key] = np.concatenate(value, axis=0)

    timestamps = []
    data = []
    for key in sorted(output):
        timestamps.append(key)
        data.append(output[key])
    data = np.stack(data, axis=0)

    example = example.assign_coords({"time": timestamps})
    for inx, var in enumerate(variables):
        mean = stats[stats["var"] == var]["mean"].values.item()
        std = stats[stats["var"] == var]["std"].values.item()
        data[:, :, inx] = data[:, :, inx] * std + mean
        if var == "prec":
            data[:, :, inx] = dbz_to_rainfall(data[:, :, inx]) * 24
        example[var] = (("time", "ens", "y", "x"), data[:, :, inx])

    # ---------------------------
    # REGRID AND SAVE TO NETCDF
    # ---------------------------
    grid = rioxarray.open_rasterio(
        os.path.join(data_path, "hammon_target_domain_for_enea_4326_smaller.tif")
    )
    # Reproject only supports 2D or 3D arrays, so first get metadata and other
    # info carried by reprojecting a sample
    ds = example[variables[0]][0].rio.reproject_match(
        grid, resampling=rasterio.enums.Resampling.nearest
    )
    ds = ds.expand_dims(dim={"time": timestamps}, axis=0).copy()
    ds = ds.to_dataset(promote_attrs=True)
    ds = ds.assign_coords({"ens": np.arange(seed - 41, seed - 40)})

    for var in variables:
        ds[var] = (
            ("time", "ens", "y", "x"),
            np.zeros((len(ds["time"]), len(ds["ens"]), len(ds["y"]), len(ds["x"]))),
        )
        for i in range(len(timestamps)):
            ds[var][i, :, :, :] = example[var][i].rio.reproject_match(
                grid, resampling=rasterio.enums.Resampling.nearest
            )

    for var in variables:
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
        for var in variables
    }
    enc["time"] = {"_FillValue": None}
    enc["x"] = {"_FillValue": None}
    enc["y"] = {"_FillValue": None}
    ds.to_netcdf(
        os.path.join(data_path, f"hammon_seasonal_inference_t_{seed}.nc"),
        encoding=enc,
    )


if __name__ == "__main__":
    # This is required for multiprocessing to work correctly
    multiprocessing.freeze_support()

    parser = argparse.ArgumentParser(description="LDM Inference")

    parser.add_argument(
        "-s",
        "--seed",
        type=int,
        default=42,
        help="Seed to initialize the model with.",
    )

    parser.add_argument(
        "-d",
        "--data-path",
        type=str,
        default="./data/",
        help="Path to the data directory.",
    )

    parser.add_argument(
        "--ae-ckpt",
        type=str,
        help="Path to the autoencoder checkpoint.",
        required=True,
    )

    parser.add_argument(
        "--ldm-ckpt",
        type=str,
        help="Path to the latent diffusion model checkpoint.",
        required=True,
    )

    parser.add_argument(
        "--targets",
        type=str,
        nargs="+",
        help="List of target variables to predict.",
        required=True,
    )

    args = parser.parse_args()
    main(args.data_path, args.ae_ckpt, args.ldm_ckpt, args.targets, args.seed)
