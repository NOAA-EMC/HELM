# SPDX-License-Identifier: Apache-2.0
from typing import Any, cast

import xarray as xr

from .regridder import Regridder


@xr.register_dataarray_accessor("axis")
class RegridDataArrayAccessor:
    """
    Xarray Accessor for regridding DataArrays.
    """

    def __init__(self, xarray_obj: xr.DataArray):
        self._obj = xarray_obj

    def to(self, target_grid: xr.Dataset | Regridder, **kwargs: Any) -> xr.DataArray:
        """
        Regrid the DataArray to a target grid or using a pre-computed Regridder.
        """
        keep_attrs = kwargs.pop("keep_attrs", True)
        if isinstance(target_grid, Regridder):
            if kwargs:
                raise TypeError(f"Unexpected options for a fitted Regridder: {', '.join(kwargs)}")
            return cast(xr.DataArray, target_grid(self._obj, keep_attrs=keep_attrs))

        source_ds = self._obj.to_dataset(name="_tmp_data")
        regridder = Regridder(source_ds, target_grid, **kwargs)
        return cast(xr.DataArray, regridder(self._obj, keep_attrs=keep_attrs))

    def get_regridder(self, target_grid: xr.Dataset, **kwargs: Any) -> Regridder:
        """
        Create a Regridder instance for this DataArray.
        """
        source_ds = self._obj.to_dataset(name="_tmp_data")
        return Regridder(source_ds, target_grid, **kwargs)


@xr.register_dataset_accessor("axis")
class RegridDatasetAccessor:
    """
    Xarray Accessor for regridding Datasets.
    """

    def __init__(self, xarray_obj: xr.Dataset):
        self._obj = xarray_obj

    def to(self, target_grid: xr.Dataset | Regridder, **kwargs: Any) -> xr.Dataset:
        """
        Regrid the Dataset to a target grid or using a pre-computed Regridder.
        """
        keep_attrs = kwargs.pop("keep_attrs", True)
        if isinstance(target_grid, Regridder):
            if kwargs:
                raise TypeError(f"Unexpected options for a fitted Regridder: {', '.join(kwargs)}")
            return cast(xr.Dataset, target_grid(self._obj, keep_attrs=keep_attrs))

        regridder = Regridder(self._obj, target_grid, **kwargs)
        return cast(xr.Dataset, regridder(self._obj, keep_attrs=keep_attrs))

    def get_regridder(self, target_grid: xr.Dataset, **kwargs: Any) -> Regridder:
        """
        Create a Regridder instance for this Dataset.
        """
        return Regridder(self._obj, target_grid, **kwargs)
