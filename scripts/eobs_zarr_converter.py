"""
MSWXZarr class to unpack and convert the nc files to a single zarr file.
"""

# %%
import os
import numpy as np
import rasterio
import xarray as xr
import zarr

from pathlib import Path
from numcodecs import Blosc
from tqdm import tqdm


class EOBSZarr:
    """Unpack and convert the nc files to a single zarr store."""

    def __init__(
        self,
        data_path: str,
        save_path: str = None,
        group_name: str = "eobs.zarr",
        chunk_size: int = 7,
        grid_path: str = None,
        verbose: bool = False,
        var_map: dict = {"rr": "prec", "tn": "tmin", "tx": "tmax"},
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

        self.grid_path = grid_path

        if save_path is None:
            self.store = zarr.DirectoryStore(
                os.path.join(self.data_path, self.group_name)
            )
        else:
            self.store = zarr.DirectoryStore(
                os.path.join(self.save_path, self.group_name)
            )

        self.var_map = var_map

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

    def reproject(
        self, ds, grid, crs=4326, x_dim="longitude", y_dim="latitude"
    ):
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

    def to_zarr(self) -> None:
        """Read the nc files and convert them to zarr in series."""
        vars = os.listdir(self.data_path)
        target_grid, target_domain = self.read_grid()

        nc_file_list = sorted(Path(self.data_path).glob("*.nc"))
        group = zarr.group(store=self.store, overwrite=True)

        coords_created = False

        # mean = {var: 0 for var in vars}
        # variance = {var: 0 for var in vars}
        # count = {var: 0 for var in vars}

        if self.verbose:
            iterator = tqdm(nc_file_list)
        else:
            iterator = nc_file_list

        for filepath in iterator:
            # Open the same file for different vars(located in different
            # directories, hence replace)
            ds = xr.open_dataset(filepath)

            ds = self.reproject(ds, target_grid)

            # Create the datasets inside zarr group first time we save the
            # data
            if not coords_created:
                coords_created = True
                x = group.create_dataset(
                    "x",
                    shape=(0),
                    compressor=self.compressor,
                )

                x.attrs["_ARRAY_DIMENSIONS"] = ["x"]

                x.append(ds.x.values)

                y = group.create_dataset(
                    "y",
                    shape=(0),
                    compressor=self.compressor,
                )

                y.attrs["_ARRAY_DIMENSIONS"] = ["y"]

                y.append(ds.y.values)

                dt = group.create_dataset(
                    "time",
                    shape=(0),
                    dtype="M8[s]",
                    compressor=self.compressor,
                    chunks=(self.chunk_size,),
                )

                dt.attrs["_ARRAY_DIMENSIONS"] = ["time"]

                dt.append(ds.time.values)

            # Get the only meaningful variable
            data_var = [
                var for var in ds.variables if var in self.var_map.keys()
            ][
                0
            ]  # Extract said variable

            data_group = group.create_dataset(
                self.var_map[data_var],
                shape=(len(ds[data_var]), len(ds.y), len(ds.x)),
                compressor=self.compressor,
                chunks=(self.chunk_size, len(ds.y), len(ds.x)),
            )
            data_group.attrs["_ARRAY_DIMENSIONS"] = ["time", "y", "x"]
            # Variable is remapped to be consistent
            group[self.var_map[data_var]] = ds[data_var].values

        zarr.consolidate_metadata(self.store)


EOBSZarr(
    data_path="/disks/ediloca/datasets/hammon/EOBS/",
    save_path="/disks/ediloca/datasets/hammon/",
    group_name="eobs.zarr",
    grid_path="/home/uazhel/hammon/data/hammon_8km_wider_grid_EPSG3035.tif",
    verbose=True,
)
