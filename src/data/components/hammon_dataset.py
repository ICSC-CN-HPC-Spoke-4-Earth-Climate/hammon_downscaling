import os
import pandas as pd

import json
import numpy as np
import torch
import xarray as xr
import zarr

from typing import Union, Dict, List, Optional
from torch.utils.data import Dataset
from tqdm import tqdm


class HammonDataset(Dataset):

    def __init__(
        self,
        dataset_dir: str,
        target_vars: Dict[str, List[str]],
        nn_lowres: bool = True,
        static_vars: list = None,
        crop_size: int = None,
        metadata_file_name: str = "metadata.csv",
        split: bool = False,
        lr_zarr_fn: str = "sps35.zarr",
        hr_zarr_fn: str = "mswx.zarr",
        recreate_metadata: bool = False,
        interleave: int = 8,
        high_res_only: bool = False,
        reduce_ens: bool = False,
        min_leadtime: int = 0,
        max_leadtime: int = 122,
        ens_member: Optional[int] = None,
    ):
        # Zarr does not read the content on open, so there is no overhead
        self.hr_dataset = zarr.open_consolidated(
            os.path.join(dataset_dir, hr_zarr_fn)
        )
        self.lr_dataset = zarr.open_consolidated(
            os.path.join(dataset_dir, lr_zarr_fn)
        )
        # Backward compatibility for saving metadata
        self.dataset_dir = dataset_dir
        self.metadata_file_name = metadata_file_name
        # Required to read the dates from the dataset
        self.target_vars = target_vars
        self.interleave = interleave

        self.high_res_only = high_res_only
        self.reduce_ens = reduce_ens

        self.min_leadtime = min_leadtime
        self.max_leadtime = max_leadtime

        self.metadata = self.generate_metadata(
            recreate_metadata=recreate_metadata,
        )

        with open(os.path.join(self.dataset_dir, lr_zarr_fn, ".vars")) as f:
            self.lr_var_map = json.load(f)

        self.split = split
        if split:
            self.hr_stat = self.calculate_statistics(
                self.hr_dataset, "high_res"
            )
            self.lr_stat = self.calculate_statistics(self.lr_dataset, "low_res")

        self.nn_lowres = nn_lowres
        self.crop_size = crop_size

        if static_vars:
            self.static_vars = static_vars
            self.static_data = self.get_static_vars(
                "static_vars/hammon_static_vars.zarr"
            )
        else:
            self.static_vars = static_vars

        # get only high res statistics
        if self.high_res_only:
            self.metadata = (
                self.metadata[["hr_index", "hr_date", "dataset"]]
                .drop_duplicates(["hr_index"])
                .reset_index(drop=True)
                .reset_index(names="idx")
            )

        # Ensebmle members are averaged => remove the duplicates
        if self.reduce_ens:
            self.metadata = (
                self.metadata.drop(columns=["idx", "ens_member"])
                .drop_duplicates(subset=["hr_date", "leadtime"])
                .reset_index(drop=True)
                .reset_index(names="idx")
            )

        if "leadtime" in self.metadata.columns:
            self.metadata = (
                self.metadata[
                    self.metadata["leadtime"].between(
                        self.min_leadtime, self.max_leadtime
                    )
                ]
                .drop(columns=["idx"])
                .reset_index(drop=True)
                .reset_index(names="idx")
            )

        self.ens_member = ens_member
        if ens_member is not None:
            self.metadata = (
                self.metadata[self.metadata["ens_member"] == ens_member]
                .drop(columns=["idx"])
                .reset_index(drop=True)
                .reset_index(names="idx")
            )

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, idx: int) -> Union[torch.Tensor, torch.Tensor, int]:
        data = self.read_data(idx)

        leadtime = data.pop("leadtime")
        ref_date = data.pop("ref_date")
        if self.nn_lowres and not self.high_res_only:
            data["low_res"] = torch.repeat_interleave(
                data["low_res"], self.interleave, dim=1
            )
            data["low_res"] = torch.repeat_interleave(
                data["low_res"], self.interleave, dim=2
            )
        # if you have static HRES vars and upscale LR stack nnLR
        # and static data!
        if self.static_vars and self.nn_lowres and not self.high_res_only:
            data["low_res"] = torch.cat(
                [data["low_res"], self.static_data], dim=0
            )

        # if you don't upscale LR but have static HRES vars, save them
        # separetly! (==LDM conditioner)
        if self.static_vars and not self.nn_lowres:
            data["static"] = self.static_data

        if self.crop_size is not None:
            data, cropping_info_list = self.random_crop(data, self.crop_size)

        if not self.high_res_only and bool(
            torch.isnan(data["low_res"]).any().item()
        ):
            print(f"LR has nans! {idx}")
            exit()
        if bool(torch.isnan(data["high_res"]).any().item()):
            print(f"HR has nans! {idx}")
            exit()

        if not self.high_res_only and self.static_vars and not self.nn_lowres:
            return (
                data["low_res"],
                data["high_res"],
                data["static"],
                str(ref_date),
                leadtime,
            )
        else:
            return (
                data["low_res"],
                data["high_res"],
                str(ref_date),
                leadtime,
            )

    def get_static_vars(self, dataset_name) -> xr.Dataset:
        print("Opening static zarr file...")
        ds = xr.open_zarr(os.path.join(self.dataset_dir, dataset_name))
        # filter on desired variables
        drop_var_list = list(set(list(ds.keys())) - set(self.static_vars))
        # print(drop_var_list)
        ds = ds.drop_vars(drop_var_list)
        # print(ds)
        static_data = torch.as_tensor(
            ds.to_array().to_numpy(), dtype=torch.float
        ).squeeze()
        # print(static_data.size())
        return static_data

    def read_data(self, idx: int) -> dict:
        data = {}
        index = self.metadata.iloc[idx]
        data["ref_date"] = index["hr_date"]
        try:
            if self.split:
                high_res_data = [
                    (
                        (
                            self.hr_dataset[var][index["hr_index"]]
                            if var != "prec"
                            else self.rainrate_to_reflectivity(
                                self.hr_dataset[var][index["hr_index"]] / 24.0
                            )
                        )
                        - self.hr_stat[self.hr_stat["var"] == var][
                            "mean"
                        ].to_numpy()
                    )
                    / self.hr_stat[self.hr_stat["var"] == var]["std"].to_numpy()
                    for var in self.target_vars["high_res"]
                ]
            else:
                high_res_data = [
                    (
                        self.hr_dataset[var][index["hr_index"]]
                        if var != "prec"
                        else self.rainrate_to_reflectivity(
                            self.hr_dataset[var][index["hr_index"]] / 24.0
                        )
                    )
                    for var in self.target_vars["high_res"]
                ]
            data["high_res"] = torch.as_tensor(
                np.stack(high_res_data), dtype=torch.float32
            )

            # Replace nan with out of bounds value. No nans == nothing happens
            data["high_res"] = torch.nan_to_num(data["high_res"], nan=-20)

            if not self.high_res_only:
                if self.reduce_ens:
                    low_res_data = self.lr_dataset[index["observation_date"]][
                        "data"
                    ][index["leadtime"], :]
                    # low_res_data = np.mean(low_res_data, axis=0)
                else:
                    low_res_data = self.lr_dataset[index["observation_date"]][
                        "data"
                    ][index["leadtime"], index["ens_member"] - 1]

                # Select only vars from target vars
                target = [
                    self.lr_var_map[var] for var in self.target_vars["low_res"]
                ]
                low_res_data = (
                    low_res_data[target]
                    if low_res_data.ndim == 3
                    else low_res_data[:, target]
                )

                if self.split:
                    # expand dimensions so that variable dimension of mean is in
                    # the front
                    if low_res_data.ndim == 4:
                        mean = self.lr_stat["mean"].to_numpy()[target][
                            np.newaxis, ..., np.newaxis, np.newaxis
                        ]
                        std = self.lr_stat["std"].to_numpy()[target][
                            np.newaxis, ..., np.newaxis, np.newaxis
                        ]
                    elif low_res_data.ndim == 3:
                        mean = self.lr_stat["mean"].to_numpy()[target][
                            ..., np.newaxis, np.newaxis
                        ]
                        std = self.lr_stat["std"].to_numpy()[target][
                            ..., np.newaxis, np.newaxis
                        ]
                    else:
                        raise ValueError(
                            "Low res data has unexpected number of dimensions"
                        )
                    low_res_data = (low_res_data - mean) / std

                if "sd" in self.target_vars["low_res"]:
                    # Replace snow depth nans with 0
                    sd_loc = target.index(self.lr_var_map["sd"])
                    self.replace_nans(low_res_data, sd_loc, 0)

                if "sst" in self.target_vars["low_res"]:
                    # Replace sea surface temp nans with -11
                    sst_loc = target.index(self.lr_var_map["sst"])
                    self.replace_nans(low_res_data, sst_loc, -11)

                data["low_res"] = torch.as_tensor(
                    low_res_data, dtype=torch.float32
                )

                # Metadata
                data["leadtime"] = index["leadtime"]

                if data["low_res"].ndim == 4:
                    data["low_res"] = data["low_res"].reshape(
                        -1, data["low_res"].shape[-2], data["low_res"].shape[-1]
                    )
            else:
                data["low_res"] = -1
                data["leadtime"] = -1
        except Exception as e:
            print("Cannot read data: " + str(e))
            raise

        return data

    def replace_nans(
        self, data: torch.Tensor, var_index: int, nan=0
    ) -> torch.Tensor:
        if data.ndim == 3:
            data[var_index] = np.nan_to_num(data[var_index], nan=nan)
        elif data.ndim == 4:
            data[:, var_index] = np.nan_to_num(data[:, var_index], nan=nan)
        else:
            raise ValueError("Low res data has unexpected number of dimensions")
        return data

    def random_crop(self, batch: dict, crop_size=128):
        try:
            ratio_hl = batch["high_res"].shape[-1] // batch["low_res"].shape[-1]
        except Exception:
            ratio_hl = 1
        height, width = batch["high_res"].shape[-2:]
        if ratio_hl != 1:
            # if low_res is not upscaled: need to pick random top and left in low_res dimension
            # and then convert them in h_res! otherwise would get disaligned low_res-high_res pairs!
            top = np.random.randint(
                0, height // ratio_hl - crop_size // ratio_hl + 1
            )
            left = np.random.randint(
                0, width // ratio_hl - crop_size // ratio_hl + 1
            )
            top = top * ratio_hl
            left = left * ratio_hl
        else:
            top = np.random.randint(0, height - crop_size + 1)
            left = np.random.randint(0, width - crop_size + 1)

        tops = {"high_res": top, "low_res": top // ratio_hl, "static": top}
        lefts = {"high_res": left, "low_res": left // ratio_hl, "static": left}
        crop_sizes = {
            "high_res": crop_size,
            "low_res": crop_size // ratio_hl,
            "static": crop_size,
        }

        if height < crop_size or width < crop_size:
            raise ValueError("Tensor size is smaller than crop size")

        resolutions = batch.keys() if not self.high_res_only else ["high_res"]
        for res_type in resolutions:
            batch[res_type] = batch[res_type][
                :,
                tops[res_type] : tops[res_type] + crop_sizes[res_type],
                lefts[res_type] : lefts[res_type] + crop_sizes[res_type],
            ]

        return batch, {"tops": tops, "lefts": lefts, "crop_sizes": crop_sizes}

    def get_ref_time(self, idx: int) -> int:
        df_unix_sec = int(
            self.metadata["ref_time"][idx].timestamp() * 10**9
        )  # self.metadata['ref_time'][idx].astype(int)/ 10**9
        return df_unix_sec

    def generate_metadata(
        self,
        recreate_metadata: bool = False,
        year_start: int = 1993,
        year_end: int = 2016,
        latest_date="2021-12-31T23:59:00",
    ) -> None:
        if (
            not os.path.isfile(
                os.path.join(self.dataset_dir, self.metadata_file_name)
            )
            or recreate_metadata
        ):
            print("Creating metadata...")
            start_date = pd.to_datetime(
                f"{year_start}0101", format="%Y%m%d"
            ).to_numpy()
            end_date = pd.to_datetime(
                f"{year_end + 1}0101", format="%Y%m%d"
            ).to_numpy()

            total_years = year_end - year_start + 1

            # hr_dataset['time'][:] to convert zarr array to np array
            # [0][0] - to extract value from array which is in tuple
            start_index = np.where(self.hr_dataset["time"][:] == start_date)[0][
                0
            ]

            # Test/validation/train split
            validation_set = [
                np.datetime64(f"{year_start}-01", "M")
                + np.timedelta64(i, "Y")
                + np.timedelta64(i % 12, "M")
                for i in range(total_years)
            ]
            test_set = [
                np.datetime64(f"{year_start}-01", "M")
                + np.timedelta64(i, "Y")
                + np.timedelta64((i + 1) % 12, "M")
                for i in range(total_years)
            ]

            def get_set(date: np.datetime64):
                if date.astype("datetime64[M]") in test_set:
                    return "test"
                if date.astype("datetime64[M]") in validation_set:
                    return "validation"
                return "train"

            meta_data = []
            for hr_inx in range(start_index, len(self.hr_dataset["time"])):
                # Get to month precision. This datetime is also
                # equivalent to yyyy-mm-01 datetime
                prediction_dates = self.get_prediction_dates(
                    self.hr_dataset["time"][hr_inx]
                )
                for p_date, leadtime in prediction_dates:
                    p_date_str = str(
                        np.datetime_as_string(p_date, "D")
                    ).replace(
                        "-", ""
                    )  # date string to use in zarr path
                    if (
                        p_date >= start_date
                        and p_date < end_date
                        and leadtime
                        < self.lr_dataset[p_date_str]["data"].shape[0]
                    ):
                        for ens_member in range(1, 41):
                            meta_data.append(
                                (
                                    hr_inx,  # index to find high res data
                                    str(
                                        np.datetime_as_string(
                                            self.hr_dataset["time"][hr_inx],
                                            "D",
                                        )
                                    ),
                                    p_date_str,
                                    leadtime,  # leadtime for encoding
                                    ens_member,  # member to use in zarr path
                                    get_set(self.hr_dataset["time"][hr_inx]),
                                )
                            )
            split_metadata = pd.DataFrame(
                meta_data,
                columns=[
                    "hr_index",
                    "hr_date",
                    "observation_date",
                    "leadtime",
                    "ens_member",
                    "dataset",
                ],
            )
            split_metadata.to_csv(
                os.path.join(self.dataset_dir, self.metadata_file_name),
                index=True,
                index_label="idx",
            )

            print("Done creating metadata...")
        else:
            print("Reading metadata...")
            split_metadata = pd.read_csv(
                os.path.join(self.dataset_dir, self.metadata_file_name),
                dtype={"observation_date": str},
            )
        split_metadata = split_metadata[
            pd.to_datetime(split_metadata["hr_date"], format="%Y-%m-%d")
            <= pd.to_datetime(latest_date)
        ]
        return split_metadata

    def get_prediction_dates(
        self, date_: np.datetime64, months: tuple = (0, 4)
    ):
        # Get to month precision. This datetime is also
        # equivalent to yyyy-mm-01 datetime. Go back to daily to get proper
        date_m_prec = date_.astype("datetime64[M]")
        # List of tuples. First element is a prediction date, second is
        # leadtime in days
        prediction_dates = [
            (
                date_m_prec - np.timedelta64(i, "M"),
                int(
                    (date_ - (date_m_prec - np.timedelta64(i, "M")))
                    / np.timedelta64(1, "D")
                ),
            )
            for i in range(*months)
        ]
        return prediction_dates

    @staticmethod
    def combine_means(mu1, mu2, m, n):
        """
        Updates old mean mu1 from m samples with mean mu2 of n samples.
        Returns the mean of the m+n samples.

        See also: https://notmatthancock.github.io/2017/03/23/simple-batch-stat-updates.html
        """
        return (m / (m + n)) * mu1 + (n / (m + n)) * mu2

    @staticmethod
    def combine_vars(v1, v2, mu1, mu2, m, n):
        """
        Updates old variance v1 from m samples with variance v2 of n samples.
        Returns the variance of the m+n samples.

        See also: https://notmatthancock.github.io/2017/03/23/simple-batch-stat-updates.htmls
        """
        return (
            (m / (m + n)) * v1
            + n / (m + n) * v2
            + m * n / (m + n) ** 2 * (mu1 - mu2) ** 2
        )

    def rainrate_to_reflectivity(self, rainrate: np.ndarray) -> np.ndarray:
        epsylon = 1e-16
        # We return 0 for any rain lighter than ~0.037mm/h
        return (10 * np.log10(200 * rainrate**1.6 + epsylon)).clip(0)

    def calculate_statistics(
        self,
        ds: zarr.Group,
        res: str,
        excluded: list = ["lat", "lon", "x", "y", "time", "date"],
    ):
        if not os.path.isfile(
            os.path.join(self.dataset_dir, f"stats_{res}.csv")
        ):
            print("Creating dataset statistics...")
            index = {"high_res": [], "low_res": {}}
            train_metadata = self.metadata[self.metadata["dataset"] == "train"]
            index["high_res"] = list(train_metadata["hr_index"].unique())
            for ob_date in list(train_metadata["observation_date"].unique()):
                ob_indexes = list(
                    train_metadata[
                        train_metadata["observation_date"] == ob_date
                    ]["leadtime"].unique()
                )
                index["low_res"][ob_date] = ob_indexes

            stats = {}
            for key in ds.keys():
                if type(ds[key]) == zarr.Array and key not in excluded:
                    # High res pass. Arrays as subgroups.
                    if key != "prec":
                        stats[key] = {
                            "mean": np.nanmean(ds[key][index["high_res"]]),
                            "std": np.nanstd(ds[key][index["high_res"]]),
                        }
                    else:
                        batch = self.rainrate_to_reflectivity(
                            ds[key][index["high_res"]] / 24.0
                        )
                        stats[key] = {
                            "mean": np.nanmean(batch),
                            "std": np.nanstd(batch),
                        }
                elif (
                    type(ds[key]) == zarr.Group
                    and key in index["low_res"].keys()
                ):
                    # Low res pass. Groups as subgroups.
                    batch = ds[key]["data"][index["low_res"][key]]
                    batch[:, :, self.lr_var_map["sd"], :, :] = np.nan_to_num(
                        batch[:, :, self.lr_var_map["sd"], :, :], nan=0.0
                    )
                    batch_mean = np.nanmean(batch, axis=(0, 1, 3, 4))
                    batch_std = np.nanstd(batch, axis=(0, 1, 3, 4))
                    batch_size = batch[:, :, 0, :, :].size
                    if stats:
                        # Scary expression explained:
                        # stats keeps track of current state of mean,
                        # std and count int

                        stats["mean"] = self.combine_means(
                            stats["mean"],
                            batch_mean,
                            stats["count"],
                            batch_size,
                        )
                        stats["std"] = np.sqrt(
                            self.combine_vars(
                                stats["std"] ** 2,  # variance
                                batch_std**2,
                                stats["mean"],  # mean
                                batch_mean,
                                stats["count"],  # counts
                                batch_size,
                            )
                        )
                        stats["count"] = stats["count"] + batch_size
                    else:
                        # init stats
                        stats["mean"] = batch_mean
                        stats["std"] = batch_std
                        stats["count"] = batch_size
            stats = pd.DataFrame(stats)
            if res == "high_res":
                stats = stats.transpose()
            stats.to_csv(
                os.path.join(self.dataset_dir, f"stats_{res}.csv"),
                index_label="var",
            )
            stats = pd.read_csv(
                os.path.join(self.dataset_dir, f"stats_{res}.csv")
            )
        else:
            print(
                "     Reading statistics from file "
                + self.dataset_dir
                + "stats_"
                + res
                + ".csv"
            )
            stats = pd.read_csv(
                os.path.join(self.dataset_dir, f"stats_{res}.csv")
            )
        return stats


if __name__ == "__main__":
    # For debug purposes
    ds = HammonDataset(
        dataset_dir="/disks/ediloca/datasets/hammon/",
        hr_zarr_fn='mswx.zarr',
        high_res_only=True,
        target_vars={
            "high_res": ["prec", "tmin", "tmax"],
        },
        split=True,
    )
    train_idxs = ds.metadata[ds.metadata['dataset']=='train']['idx'].to_list()
    for inx in tqdm(train_idxs):
        ds.__getitem__(inx)
