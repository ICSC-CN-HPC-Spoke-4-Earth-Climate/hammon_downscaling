"""
SPS35Zarr class to unpack and convert the nc files to a single zarr file.
"""

# %%
import datetime
import os
import numpy as np
import rasterio
import re
import xarray as xr
import zarr

from pathlib import Path
from numcodecs import Blosc
from tqdm import tqdm


class SPS35Zarr:
    """Unpack and convert the nc files to a single zarr file."""

    def __init__(
        self,
        data_path: str,
        save_path: str = None,
        group_name: str = "sps35.zarr",
        rename_map: dict = {
            "hus": "q",
            "ta": "t",
            "ua": "u",
            "va": "v",
            "zg": "z",
            "psl": "mslp",
            "rsds": "ssrd",
            "tas": "t2m",
            "uas": "u10",
            "vas": "v10",
            "lwee": "e",
            "lwesnw": "sd",
            "tso": "sst",
        },
        chunk_size: int = 7,
        invert_vars: list = None,
        grid_path: str = None,
        verbose: bool = False,
    ) -> None:
        """
        Initialize the class and automatically call the to_zarr function.
        """
        self.data_path = os.path.abspath(data_path)
        self.save_path = (
            os.path.abspath(save_path) if save_path is not None else None
        )
        self.compressor = Blosc(cname="zstd", clevel=9)
        self.chunk_size = chunk_size
        self.group_name = group_name
        self.verbose = verbose

        self.invert_vars = invert_vars

        self.grid_path = grid_path

        self.rename_map = rename_map

        if save_path is None:
            self.store = zarr.DirectoryStore(
                os.path.join(self.data_path, self.group_name)
            )
        else:
            self.store = zarr.DirectoryStore(
                os.path.join(self.save_path, self.group_name)
            )

        self.to_zarr()

    def read_grid(self):
        """
        Read the grid file and process it. Returns the grid and coordinates
        in  the target domain.
        """
        target_grid = xr.open_dataset(self.grid_path, engine="rasterio")
        target_grid = target_grid.rename({"band_data": "target_area"})
        target_grid = target_grid.sel(band=1)
        target_grid = target_grid.reset_coords(["band"], drop=True)

        target_grid_in_orig_crs = target_grid.rio.reproject(4326)
        target_domain = {
            "min_lat": target_grid_in_orig_crs.coords["y"].min().values - 0.2,
            "min_lon": target_grid_in_orig_crs.coords["x"].min().values - 0.2,
            "max_lat": target_grid_in_orig_crs.coords["y"].max().values + 0.2,
            "max_lon": target_grid_in_orig_crs.coords["x"].max().values + 0.2,
        }

        return target_grid, target_domain

    def reproject(self, ds, grid, crs=4326, x_dim="lon", y_dim="lat"):
        # Prepare the crs for transformation
        ds.rio.write_crs(crs, inplace=True).rio.set_spatial_dims(
            x_dim=x_dim,
            y_dim=y_dim,
            inplace=True,
        ).rio.write_coordinate_system(inplace=True)

        # Reproject
        ds = ds.rio.reproject_match(
            grid, resampling=rasterio.enums.Resampling.nearest
        )
        return ds

    @staticmethod
    def combine_means(mu1, mu2, m, n):
        """
        Updates old mean mu1 from m samples with mean mu2 of n samples.
        Returns the mean of the m+n samples.
        """
        return (m / (m + n)) * mu1 + (n / (m + n)) * mu2

    @staticmethod
    def combine_vars(v1, v2, mu1, mu2, m, n):
        """
        Updates old variance v1 from m samples with variance v2 of n samples.
        Returns the variance of the m+n samples.
        """
        return (
            (m / (m + n)) * v1
            + n / (m + n) * v2
            + m * n / (m + n) ** 2 * (mu1 - mu2) ** 2
        )

    @staticmethod
    def dt64_to_dt(dt64: np.datetime64):
        return datetime.datetime.fromtimestamp(
            int(dt64) / 1e9, datetime.timezone.utc
        )

    def to_zarr(self) -> None:
        """Read the nc files and convert them to zarr in series."""
        target_grid, target_domain = self.read_grid()

        nc_file_list = sorted(Path(self.data_path).glob("**/*.nc"))
        group = zarr.group(store=self.store, overwrite=True)

        self.var_map = self.extract_variables(nc_file_list)

        if self.verbose:
            iterator = tqdm(nc_file_list)
        else:
            iterator = nc_file_list

        member_pattern = re.compile(
            r"cmcc_CMCC-CM2-v\d{8}_(hindcast|forecast)_S\d{10}"
            r"_.+_r(?P<member>\d{2})i\d{2}p\d{2}.nc"
        )

        # Flag to create coordinates array from the first file
        coords_created = False

        for filepath in iterator:

            member_label = int(
                member_pattern.search(str(filepath)).group("member")
            ) - 1
            ds = xr.open_dataset(filepath)

            main_var, var_label = self.extract_main_var(ds)

            # Some files have leadtime instead of time for some reason
            time_var = "time" if "time" in list(ds.variables) else "leadtime"
            time_label = self.dt64_to_dt(ds[time_var][0]).strftime("%Y%m%d")

            if "plev" in list(ds.variables):

                # Reprojection is done in chunks by plev because reprojection only
                # supports 2- or 3-dimensional arrays, while we have 4(including
                # pressure levels).
                for inx, level in enumerate(ds.plev):
                    reprojected_ds = self.reproject(
                        ds[main_var][:, inx, :, :], target_grid
                    )
                    self.write_data(
                        group,
                        reprojected_ds,
                        var_label=f"{var_label}_{level.values}",
                        ens_label=member_label,
                        time_label=time_label,
                        time_var=time_var,
                    )
            else:
                # No plevels so extract data directly
                reprojected_ds = self.reproject(ds[main_var], target_grid)
                self.write_data(
                    group,
                    reprojected_ds,
                    var_label=var_label,
                    ens_label=member_label,
                    time_label=time_label,
                    time_var=time_var,
                )

            if not coords_created:
                coords_created = True

                x = group.create_dataset(
                    "x",
                    shape=(0),
                    compressor=self.compressor,
                )

                x.attrs["_ARRAY_DIMENSIONS"] = ["x"]

                x.append(reprojected_ds.x.values)

                y = group.create_dataset(
                    "y",
                    shape=(0),
                    compressor=self.compressor,
                )

                y.attrs["_ARRAY_DIMENSIONS"] = ["y"]

                y.append(reprojected_ds.y.values)

        zarr.consolidate_metadata(self.store)

    def extract_variables(self, filelist: list):
        """
        This function takes the first file from the filelist and fetches
        all the files that store variables corresponding to the same data
        and ensemble member to form a complete variable list.
        """
        base_filename = filelist[0]

        # Extract identificators: reference date and ensemble member
        file_pattern = re.compile(
            r"cmcc_CMCC-CM2-v\d{8}_(hindcast|forecast)_S(?P<ref_date>\d{10})"
            r"_.+_r(?P<member>\d{2})i\d{2}p\d{2}.nc"
        )
        match_ = file_pattern.fullmatch(base_filename.name)
        ref_date = match_.group("ref_date")
        member = match_.group("member")

        # Create a more specific file pattern
        spec_pattern = re.compile(
            r"cmcc_CMCC-CM2-v\d{8}_(hindcast|forecast)_S"
            + ref_date
            + r"_.+_r"
            + member
            + r"i\d{2}p\d{2}.nc"
        )
        # Since the files are sorted all of the necessary files should be in
        # the beginning. To avaoid big overhead of iterating over all files
        # let's take first 2000 of them(for sure we should find all necessary
        # files)
        var_files = [
            file
            for file in filelist[:2000]
            if spec_pattern.fullmatch(file.name)
        ]

        # Extract variable names from the dataset
        var_list = []
        for file in var_files:
            ds = xr.open_dataset(file)
            main_var, var_label = self.extract_main_var(ds)
            if "plev" in list(ds.variables):
                for level in ds.plev:
                    var_list.append(f"{var_label}_{level.values}")
            else:
                var_list.append(var_label)
        # return a dict that maps variable to its position in the tensor
        # sort to maintain consistency
        return {var: inx for inx, var in enumerate(sorted(var_list))}

    def extract_main_var(self, ds: xr.Dataset):
        main_var = None
        for key in list(ds.keys()):
            # Stays None until a suitable key is found
            main_var = key if "bnds" not in key else main_var
        var_label = self.rename_map[main_var] if self.rename_map else main_var
        return main_var, var_label

    def init_data_group(self, group, ds, time_label, time_var):
        data_group = group.create_group(time_label)
        # create date storage
        dt = data_group.create_dataset(
            "time",
            shape=(0),
            dtype="M8[s]",
            compressor=self.compressor,
            chunks=(self.chunk_size,),
        )
        dt.attrs["_ARRAY_DIMENSIONS"] = ["time"]

        dt.append(ds[time_var].values)

        # Reading ens members per year is PITS so it's hardcoded
        ds = data_group.create_dataset(
            "data",
            shape=(
                len(dt),
                40 if int(time_label[:4]) < 2017 else 50,  # ens number
                len(self.var_map),
                ds.shape[1],
                ds.shape[2],
            ),
            compressor=self.compressor,
            chunks=(
                1,
                1,
                len(self.var_map),
                ds.shape[1],
                ds.shape[2],
            ),
        )
        ds.attrs["_ARRAY_DIMENSIONS"] = ["time", "ens_member", "var", "y", "x"]

        return data_group

    def write_data(
        self,
        group: zarr.Group,
        ds: xr.DataArray,
        var_label: str = None,
        ens_label: int = None,
        time_label: str = None,
        time_var: str = None,
    ):
        try:
            data_group = group[time_label]
        except KeyError:
            data_group = self.init_data_group(group, ds, time_label, time_var)

        data_group["data"][:, ens_label, self.var_map[var_label]] = ds.values


SPS35Zarr(
    data_path="/disks/ediloca/datasets/SPS3.5",
    save_path="/disks/ediloca/datasets/",
    group_name="sps35.zarr",
    grid_path="/home/uazhel/hammon/data/hammon_64km_wider_grid_EPSG3035.tif",
    verbose=True,
)
