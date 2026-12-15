# SPDX-License-Identifier: Apache-2.0
"""Public horizontal regridding API built on the compiled AXIS engine.

Defines :class:`Regridder`, which generates or loads interpolation weights and
applies them to NumPy, xarray, or Dask-backed fields, including distributed
execution where weights are installed once per worker.
"""

import logging
import time
import uuid
from typing import Any

import numpy as np
import xarray as xr

from . import axis_py
from .core import _apply_weights_core, _validate_core_dimension_chunks, _WeightLease
from .grid import (
    CurvilinearGrid,
    GaussianGrid,
    Geometry,
    GridFactory,
    RectilinearGrid,
    XarrayGeometry,
    _get_mesh_info,
)

logger = logging.getLogger("axis")


_METHODS = {
    "bilinear": axis_py.Method.Bilinear,
    "nearest": axis_py.Method.NearestNeighbor,
    "nearest_neighbor": axis_py.Method.NearestNeighbor,
    "bicubic": axis_py.Method.Bicubic,
    "patch": axis_py.Method.Patch,
    "conservative": axis_py.Method.Conservative,
    "conservative1storder": axis_py.Method.Conservative,
    "conservative2nd": axis_py.Method.Conservative2ndOrder,
    "conservative2ndorder": axis_py.Method.Conservative2ndOrder,
}
_LINE_TYPES = {"great_circle": axis_py.LineType.GreatCircle, "cartesian": axis_py.LineType.Cartesian}
_NORM_TYPES = {"dstarea": axis_py.NormType.DstArea, "fracarea": axis_py.NormType.FracArea}
_UNMAPPED_ACTIONS = {"ignore": axis_py.UnmappedAction.Ignore, "error": axis_py.UnmappedAction.Error}


def _enum_option(name, value, options):
    try:
        return options[value.lower()]
    except (AttributeError, KeyError) as exc:
        raise ValueError(f"Unknown {name}: {value!r}. Choose from {list(options)}") from exc


def _to_geometry(obj, method, *, periodic):
    if isinstance(obj, Geometry):
        return obj
    if isinstance(obj, (xr.Dataset, xr.DataArray)):
        return GridFactory.from_xarray(obj, method=method, periodic=periodic)
    if isinstance(obj, dict):
        return GridFactory.from_dict(obj, periodic=periodic)
    raise TypeError(f"Unsupported geometry container: {type(obj)}")


def _spatial_layout(geometry, mesh):
    if isinstance(geometry, XarrayGeometry):
        ds = geometry.ds
        if isinstance(ds, xr.DataArray):
            ds = ds.to_dataset(name="_axis_field")
        _, _, shape, dims, unstructured = _get_mesh_info(ds, geometry.method)
    elif isinstance(geometry, (RectilinearGrid, GaussianGrid)):
        shape, dims, unstructured = (len(geometry.lats), len(geometry.lons)), ("lat", "lon"), False
    elif isinstance(geometry, CurvilinearGrid):
        shape, dims, unstructured = geometry.lons.shape, ("y", "x"), False
    else:
        shape, dims, unstructured = (mesh.n_cells,), ("ncol",), True

    if np.prod(shape) != mesh.n_cells:
        raise ValueError(f"Grid shape {shape} does not match the mesh's {mesh.n_cells} cells")
    return shape, dims, unstructured


def _set_cell_mask(mesh, mask):
    if mask is not None:
        mesh.set_cell_mask(np.asarray(mask, dtype=np.int32).ravel())


class Regridder:
    """
    Exascale-ready spatial regridder wrapping AXIS's compiled Kokkos-parallel engine.

    Supports NumPy eager arrays, xarray Datasets/DataArrays, and Dask-backed lazy
    arrays on synchronous, threaded, or Dask Distributed schedulers.
    """

    source_grid_ds: xr.Dataset | xr.DataArray | None
    target_grid_ds: xr.Dataset | xr.DataArray | None
    _shape_source: tuple[int, ...]
    _shape_target: tuple[int, ...]
    _dims_source: tuple[str, ...]
    _dims_target: tuple[str, ...]
    _src_geom: Geometry | None
    _dst_geom: Geometry | None

    def __init__(
        self,
        ds_in: Geometry | xr.Dataset | dict | None = None,
        ds_out: Geometry | xr.Dataset | dict | None = None,
        method: str = "bilinear",
        periodic: bool = False,
        unmapped: str = "ignore",
        skipna: bool = False,
        na_thres: float = 1.0,
        line_type: str = "great_circle",
        weights_file: str | None = None,
        src_mask: np.ndarray | xr.DataArray | None = None,
        dst_mask: np.ndarray | xr.DataArray | None = None,
        norm_type: str = "fracarea",
        extrap_method: str | None = None,
        use_limiter: bool | None = None,
    ):
        """
        Initialize the regridder by generating spatial interpolation weights in C++,
        or by reloading pre-computed weights from a file.
        """
        self.method = method
        self.periodic = periodic
        self.unmapped = unmapped
        self.line_type = line_type
        self.skipna = skipna
        self.na_thres = na_thres
        self.norm_type = norm_type
        self.extrap_method = extrap_method
        self.use_limiter = use_limiter
        self._uid = str(uuid.uuid4())
        self._weights_matrix: axis_py.Matrix | None = None
        self._serialized_weights: bytes | None = None
        self._total_weights: np.ndarray | None = None
        self._lease: _WeightLease | None = None
        self.source_grid_ds = None
        self.target_grid_ds = None
        self._src_geom = None
        self._dst_geom = None
        _enum_option("norm_type", norm_type, _NORM_TYPES)
        _enum_option("unmapped action", unmapped, _UNMAPPED_ACTIONS)

        if weights_file is not None:
            # Load pre-computed weights from file, completely bypassing weight generation
            with open(weights_file, "rb") as f:
                self._serialized_weights = f.read()
            self._weights_matrix = axis_py.Matrix.from_bytes(self._serialized_weights)
            self._weights_matrix.to_csr()

            self._shape_source = (self._weights_matrix.n_src,)
            self._dims_source = ("ncol",)
            self._shape_target = (self._weights_matrix.n_dst,)
            self._dims_target = ("ncol",)
            self._is_unstructured_src = True

            if isinstance(ds_in, (xr.Dataset, xr.DataArray)):
                _, _, self._shape_source, self._dims_source, self._is_unstructured_src = _get_mesh_info(ds_in)
                self.source_grid_ds = ds_in
            if isinstance(ds_out, (xr.Dataset, xr.DataArray)):
                _, _, self._shape_target, self._dims_target, _ = _get_mesh_info(ds_out)
                self.target_grid_ds = ds_out
            if self.skipna:
                self._total_weights = axis_py.apply_weights(self._weights_matrix, np.ones(self._weights_matrix.n_src))
        else:
            if ds_in is not None and ds_out is not None:
                self.fit(ds_in, ds_out, src_mask=src_mask, dst_mask=dst_mask)

    def fit(
        self,
        src: Geometry | xr.Dataset | dict,
        dst: Geometry | xr.Dataset | dict,
        src_mask: np.ndarray | xr.DataArray | None = None,
        dst_mask: np.ndarray | xr.DataArray | None = None,
    ) -> "Regridder":
        """
        Generate spatial interpolation weights (SpMV matrices) from source to destination.
        """
        self._reset_weights()
        self._uid = str(uuid.uuid4())
        t0 = time.perf_counter()
        logger.info("AXIS: Initiating high-performance weight matrix generation...")

        self._axis_method = _enum_option("interpolation method", self.method, _METHODS)
        self._axis_line_type = _enum_option("line type", self.line_type, _LINE_TYPES)
        config = {
            "method": self._axis_method,
            "line_type": self._axis_line_type,
            "norm_type": _enum_option("norm_type", self.norm_type, _NORM_TYPES),
            "unmapped": _enum_option("unmapped action", self.unmapped, _UNMAPPED_ACTIONS),
        }
        if self.extrap_method is not None:
            config["extrap_method"] = self.extrap_method
        if self.use_limiter is not None:
            config["use_limiter"] = self.use_limiter

        self._src_geom = _to_geometry(src, self.method, periodic=self.periodic)
        self._dst_geom = _to_geometry(dst, self.method, periodic=False)
        src_mesh = self._src_geom.to_mesh()
        dst_mesh = self._dst_geom.to_mesh()
        self._shape_source, self._dims_source, self._is_unstructured_src = _spatial_layout(self._src_geom, src_mesh)
        self._shape_target, self._dims_target, _ = _spatial_layout(self._dst_geom, dst_mesh)
        self.source_grid_ds = self._src_geom.ds if isinstance(self._src_geom, XarrayGeometry) else None
        self.target_grid_ds = self._dst_geom.ds if isinstance(self._dst_geom, XarrayGeometry) else None

        _set_cell_mask(src_mesh, src_mask)
        _set_cell_mask(dst_mesh, dst_mask)
        self._weights_matrix = axis_py.generate_weights(src_mesh, dst_mesh, config)
        self._weights_matrix.to_csr()
        self._serialized_weights = self._weights_matrix.to_bytes()

        # Compute total weights sum for NaN-aware re-normalization
        if self.skipna:
            self._total_weights = np.array(
                axis_py.apply_weights(self._weights_matrix, np.ones(self._weights_matrix.n_src))
            ).flatten()
        else:
            self._total_weights = None

        elapsed = time.perf_counter() - t0
        logger.info(
            f"AXIS: Weight generation compiled successfully in {elapsed:.4f} seconds. "
            f"Mapped: {self._weights_matrix.n_src} source nodes -> {self._weights_matrix.n_dst} target nodes. "
            f"Weight database size: {len(self._serialized_weights) / (1024 * 1024) if self._serialized_weights else 0.0:.3f} MB."
        )

        return self

    def __repr__(self) -> str:
        """
        Return a rich textual summary of the Regridder's properties and compiled weights database.
        """
        if self._weights_matrix is None:
            return f"<axis.Regridder (unfit, method={self.method})>"

        n_src = self._weights_matrix.n_src
        n_dst = self._weights_matrix.n_dst
        serialized_size = len(self._serialized_weights) if self._serialized_weights else 0
        size_mb = serialized_size / (1024 * 1024)

        return (
            f"axis.Regridder\n"
            f"  Interpolation Method : {self.method}\n"
            f"  Source Grid Shape    : {self._shape_source} ({n_src} elements)\n"
            f"  Target Grid Shape    : {self._shape_target} ({n_dst} elements)\n"
            f"  Periodic Boundaries  : {self.periodic}\n"
            f"  Great Circle Lines   : {self.line_type == 'great_circle'}\n"
            f"  Weight Database Size : {size_mb:.3f} MB"
        )

    def to_file(self, filename: str) -> None:
        """
        Save the compiled sparse regridding weights to a binary file for future reuse.
        """
        if self._serialized_weights is None:
            raise RuntimeError("Cannot save weights: Regridder has not been compiled or fit.")
        with open(filename, "wb") as f:
            f.write(self._serialized_weights)

    def close(self) -> None:
        """Release the current weights and invalidate lazy graphs that use them."""
        if self._lease is not None:
            self._lease.release()
        self._reset_weights()

    def _reset_weights(self) -> None:
        self._lease = None
        self._weights_matrix = None
        self._serialized_weights = None
        self._total_weights = None

    def _prepare_dask_weights(self, client) -> _WeightLease:
        """Cache one generation and attach its lease to every lazy apply task."""
        if self._lease is None:
            weights_key = f"weights_{self._uid}"
            total_key = f"tw_{self._uid}_sum" if self._total_weights is not None else None
            self._lease = _WeightLease(weights_key, self._weights_matrix, self._total_weights, total_key)

        if client is not None:
            if self._serialized_weights is None:
                assert self._weights_matrix is not None
                self._serialized_weights = self._weights_matrix.to_bytes()
            self._lease.register(client, f"axis-weights-{self._uid}", self._serialized_weights, self._total_weights)
        return self._lease

    def to_esmf(self, filename: str) -> None:
        """
        Save the compiled sparse regridding weights to an ESMF/SCRIP-compliant NetCDF file.
        """
        if self._weights_matrix is None:
            raise RuntimeError("Cannot save weights: Regridder has not been compiled or fit.")
        if self._weights_matrix.has_linear_reconstruction:
            raise ValueError(
                "ESMF weight export does not support field-dependent linear reconstruction "
                "(Conservative2ndOrder); the file would silently contain only 1st-order weights."
            )
        if not hasattr(axis_py, "write_esmf"):
            raise RuntimeError("ESMF weight export is unavailable. AXIS was compiled without NetCDF support.")
        axis_py.write_esmf(filename, self._weights_matrix)

    @classmethod
    def from_esmf(cls, filename: str, src_grid: xr.Dataset, dst_grid: xr.Dataset, skipna: bool = False) -> "Regridder":
        """
        Load a Regridder instance from an ESMF-compliant NetCDF weight file.
        """
        if not hasattr(axis_py, "read_esmf"):
            raise RuntimeError("ESMF weight import is unavailable. AXIS was compiled without NetCDF support.")

        regridder = cls(method="esmf", skipna=skipna)

        regridder._weights_matrix = axis_py.read_esmf(filename)
        regridder._weights_matrix.to_csr()
        regridder._serialized_weights = None

        # Extract coordinate information and dimensions
        _, _, regridder._shape_source, regridder._dims_source, regridder._is_unstructured_src = _get_mesh_info(src_grid)
        _, _, regridder._shape_target, regridder._dims_target, _ = _get_mesh_info(dst_grid)

        # Save original datasets for coordinate matching
        regridder.source_grid_ds = src_grid
        regridder.target_grid_ds = dst_grid

        # Compute total weights sum for NaN-aware re-normalization
        if skipna:
            import numpy as np

            regridder._total_weights = np.array(
                axis_py.apply_weights(regridder._weights_matrix, np.ones(regridder._weights_matrix.n_src))
            ).flatten()
        else:
            regridder._total_weights = None

        return regridder

    def transform(
        self,
        obj: xr.DataArray | xr.Dataset | np.ndarray,
        keep_attrs: bool = True,
    ) -> xr.DataArray | xr.Dataset | np.ndarray:
        """
        Apply spatial remapping to the input object (NumPy array, xarray.DataArray, or xarray.Dataset).
        """

        if not isinstance(obj, (xr.Dataset, xr.DataArray, np.ndarray)) and not hasattr(obj, "__array__"):
            raise TypeError("Input object must be an xarray.DataArray, xarray.Dataset, or numpy.ndarray")

        if self._weights_matrix is None:
            raise RuntimeError("Regridder must be fit to grids before calling transform().")

        if isinstance(obj, xr.Dataset):
            return self._regrid_dataset(obj, keep_attrs=keep_attrs)
        if isinstance(obj, xr.DataArray):
            return self._regrid_dataarray(obj, keep_attrs=keep_attrs)

        arr = np.asarray(obj)
        dims_source: tuple[str, ...]
        if arr.ndim == 1 and arr.size == self._weights_matrix.n_src:
            dims_source = ("ncol",)
        else:
            dims_source = self._dims_source
            spatial_shape = arr.shape[-len(dims_source) :]
            if spatial_shape != self._shape_source:
                raise ValueError(f"Trailing dimensions {spatial_shape} must match source grid shape {self._shape_source}")

        # Keep the floating-point result of the original single-field path.
        single_field = arr.ndim == 1 or arr.shape == self._shape_source
        if single_field and arr.dtype not in (np.float32, np.float64):
            arr = arr.astype(np.float64, copy=False)

        return _apply_weights_core(
            arr,
            self._weights_matrix,
            dims_source,
            self._shape_target,
            skipna=self.skipna,
            total_weights=self._total_weights,
            na_thres=self.na_thres,
        )

    def __call__(
        self,
        obj: xr.DataArray | xr.Dataset | np.ndarray,
        keep_attrs: bool = True,
    ) -> xr.DataArray | xr.Dataset | np.ndarray:
        """
        Apply spatial remapping. Transparently handles NumPy, xarray, and remote Dask blocks.
        """
        return self.transform(obj, keep_attrs=keep_attrs)

    def _regrid_dataset(self, ds: xr.Dataset, *, keep_attrs: bool) -> xr.Dataset:
        """Remap all spatial variables inside a Dataset."""
        regridded_vars = {}
        for var in ds.data_vars:
            da = ds[var]
            if all(dim in da.dims for dim in self._dims_source):
                regridded_vars[var] = self._regrid_dataarray(da, keep_attrs=keep_attrs)
            else:
                regridded_vars[var] = da

        res = xr.Dataset(regridded_vars, attrs=ds.attrs if keep_attrs else None)
        # Inherit non-spatial global coordinates
        for c in ds.coords:
            if c not in res.coords and set(ds[c].dims).intersection(set(self._dims_source)) == set():
                res = res.assign_coords({c: ds[c]})
        return res

    def _regrid_dataarray(self, da_in: xr.DataArray, *, keep_attrs: bool) -> xr.DataArray:
        """Remap a single DataArray, including Dask-lazy execution paths."""
        # Detect if input array is backed by Dask
        is_dask = hasattr(da_in.data, "dask")

        input_core_dims = list(self._dims_source)
        spatial_shape = tuple(da_in.sizes.get(dim) for dim in input_core_dims)
        if spatial_shape != self._shape_source:
            raise ValueError(
                f"Dimensions {self._dims_source} must match source grid shape {self._shape_source}; got {spatial_shape}"
            )
        temp_output_core_dims = [f"{d}_regridded" for d in self._dims_target]

        weights_arg: axis_py.Matrix | _WeightLease | None = self._weights_matrix
        total_weights_arg: np.ndarray | str | None = self._total_weights

        if is_dask:
            _validate_core_dimension_chunks(
                da_in,
                self._dims_source,
                "horizontal regridding",
                input_name="field",
            )

            # Register serialized weights through Dask's worker lifecycle API.
            try:
                import dask.distributed

                client = dask.distributed.get_client()
            except ImportError as exc:
                import dask

                if dask.config.get("scheduler") == "distributed":
                    raise RuntimeError(
                        "The distributed scheduler was requested, but Dask Distributed is not installed. "
                        "Install AXIS with `pip install 'axis-regrid[distributed]'` or `uv sync --extra distributed`."
                    ) from exc
                client = None
            except ValueError:
                client = None

            lease = self._prepare_dask_weights(client)
            weights_arg = lease
            total_weights_arg = lease.total_key

        # Execute parallelized map-blocks SpMV using apply_ufunc
        out = xr.apply_ufunc(
            _apply_weights_core,
            da_in,
            kwargs={
                "weights_matrix": weights_arg,
                "dims_source": self._dims_source,
                "shape_target": self._shape_target,
                "skipna": self.skipna,
                "total_weights": total_weights_arg,
                "na_thres": self.na_thres,
            },
            input_core_dims=[input_core_dims],
            output_core_dims=[temp_output_core_dims],
            dask="parallelized",
            vectorize=False,
            output_dtypes=[da_in.dtype],
            dask_gufunc_kwargs={
                "output_sizes": dict(zip(temp_output_core_dims, self._shape_target, strict=False)),
                "allow_rechunk": False,
            },
        )

        # Rename temporary output dimensions to target dimension names
        rename_dict = {temp: orig for temp, orig in zip(temp_output_core_dims, self._dims_target, strict=False) if temp in out.dims}
        if rename_dict:
            out = out.rename(rename_dict)

        # Assign coordinates from target grid
        target_coords: dict[Any, Any] = {}
        if self.target_grid_ds is not None:
            for c in self.target_grid_ds.coords:
                c_dims = set(self.target_grid_ds.coords[c].dims)
                if c_dims.issubset(set(self._dims_target)):
                    target_coords[c] = self.target_grid_ds.coords[c]
        else:
            if isinstance(self._dst_geom, (RectilinearGrid, GaussianGrid, CurvilinearGrid)):
                if self._dst_geom.lons.ndim == 1:
                    target_coords["lat"] = self._dst_geom.lats
                    target_coords["lon"] = self._dst_geom.lons
                else:
                    target_coords["lat"] = (("y", "x"), self._dst_geom.lats)
                    target_coords["lon"] = (("y", "x"), self._dst_geom.lons)

        if target_coords:
            out = out.assign_coords(target_coords)
        out.name = da_in.name
        out.attrs = da_in.attrs.copy() if keep_attrs else {}
        return out

    def regrid_categorical(
        self,
        da_in: xr.DataArray,
        categories: list | dict | None = None,
        prefix: str = "fraction_",
    ) -> xr.Dataset:
        """
        Remap high-resolution categorical data (e.g., land-use classes) to coarse grid fractions.

        Parameters
        ----------
        da_in : xr.DataArray
            Categorical input DataArray containing integer class codes or IDs.
        categories : list or dict, optional
            If a list, computes fractions only for the specified category IDs.
            If a dict, maps category ID (key) to its corresponding string name (value)
            for the output variables.
            If None (default), automatically discovers all unique non-NaN category IDs.
        prefix : str, default "fraction_"
            Prefix to prepend to the output variable names (e.g. "fraction_forest").

        Returns
        -------
        xr.Dataset
            A dataset containing the fractional coverage for each category as separate variables.
        """
        import numpy as np

        if not isinstance(da_in, xr.DataArray):
            raise TypeError("Input categorical object must be an xarray.DataArray")

        # 1. Identify category values to extract
        if categories is None:
            # Drop NaNs and extract unique values
            flat_vals = da_in.values.ravel()
            unique_vals = np.unique(flat_vals[~np.isnan(flat_vals)])
            category_mapping = {int(val): str(int(val)) for val in unique_vals}
        elif isinstance(categories, dict):
            category_mapping = categories
        elif isinstance(categories, (list, tuple, np.ndarray)):
            category_mapping = {int(val): str(int(val)) for val in categories}
        else:
            raise TypeError("categories must be a list, dict, or None")

        # 2. Iterate and remap each category
        regridded_vars = {}
        for cat_id, cat_name in category_mapping.items():
            # Build binary indicator mask
            indicator = (da_in == cat_id).astype(float)

            # Carry over coordinates and metadata for exact spatial mapping
            indicator = indicator.copy(deep=True)

            # Remap via self
            fraction_da = self(indicator, keep_attrs=False)

            # Form clean variable name
            var_name = f"{prefix}{cat_name}"
            regridded_vars[var_name] = fraction_da

        return xr.Dataset(regridded_vars)
