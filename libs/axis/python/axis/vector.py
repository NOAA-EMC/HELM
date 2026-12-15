# SPDX-License-Identifier: Apache-2.0
from collections.abc import Hashable
from typing import Any

import numpy as np
import xarray as xr

from . import axis_py
from .grid import CurvilinearGrid, GaussianGrid, Geometry, RectilinearGrid, XarrayGeometry
from .regridder import _LINE_TYPES, _enum_option, _set_cell_mask, _spatial_layout, _to_geometry

_VECTOR_METHODS = {
    "bilinear": axis_py.Method.Bilinear,
    "nearest": axis_py.Method.NearestNeighbor,
    "nearest_neighbor": axis_py.Method.NearestNeighbor,
}


class VectorRegridder:
    """
    Coupled horizontal vector interpolator (e.g. for winds and currents)
    accounting for grid-frame rotation.
    """

    def __init__(
        self,
        src: Geometry | xr.Dataset | dict,
        dst: Geometry | xr.Dataset | dict,
        method: str = "bilinear",
        src_alpha: np.ndarray | None = None,
        dst_alpha: np.ndarray | None = None,
        *,
        periodic: bool = False,
        line_type: str = "great_circle",
        src_mask: np.ndarray | xr.DataArray | None = None,
        dst_mask: np.ndarray | xr.DataArray | None = None,
    ):
        config = {
            "method": _enum_option("vector interpolation method", method, _VECTOR_METHODS),
            "line_type": _enum_option("line type", line_type, _LINE_TYPES),
        }
        self._src_geom = _to_geometry(src, method, periodic=periodic)
        self._dst_geom = _to_geometry(dst, method, periodic=False)
        src_mesh = self._src_geom.to_mesh()
        dst_mesh = self._dst_geom.to_mesh()
        self._src_shape, _, _ = _spatial_layout(self._src_geom, src_mesh)
        self._dst_shape, self._dst_dims, _ = _spatial_layout(self._dst_geom, dst_mesh)
        _set_cell_mask(src_mesh, src_mask)
        _set_cell_mask(dst_mesh, dst_mask)

        n_src_cells = src_mesh.n_cells
        n_dst_cells = dst_mesh.n_cells

        if src_alpha is None:
            src_alpha = np.zeros(n_src_cells, dtype=np.float64)
        else:
            src_alpha = np.asarray(src_alpha, dtype=np.float64)

        if dst_alpha is None:
            dst_alpha = np.zeros(n_dst_cells, dtype=np.float64)
        else:
            dst_alpha = np.asarray(dst_alpha, dtype=np.float64)

        self._W_u, self._W_v = axis_py.generate_vector_weights(src_mesh, dst_mesh, src_alpha, dst_alpha, config)

    def transform(
        self, u: np.ndarray | xr.DataArray, v: np.ndarray | xr.DataArray
    ) -> tuple[np.ndarray | xr.DataArray, np.ndarray | xr.DataArray]:
        """
        Remap and rotate (u, v) wind or current components simultaneously.
        """
        is_xarray = isinstance(u, xr.DataArray) and isinstance(v, xr.DataArray)

        u_arr = np.asarray(u.values if isinstance(u, xr.DataArray) else u, dtype=np.float64)
        v_arr = np.asarray(v.values if isinstance(v, xr.DataArray) else v, dtype=np.float64)

        n_spatial = self._W_u.n_src // 2
        if u_arr.shape != v_arr.shape:
            raise ValueError("Vector components must have matching shapes")
        if u_arr.ndim == 1 and u_arr.size == n_spatial:
            other_dims_shape = ()
        elif u_arr.shape[-len(self._src_shape) :] == self._src_shape:
            other_dims_shape = u_arr.shape[: -len(self._src_shape)]
        else:
            raise ValueError(f"Trailing vector dimensions must match source grid shape {self._src_shape}")
        n_other = int(np.prod(other_dims_shape))

        flat_u = u_arr.reshape(n_other, n_spatial)
        flat_v = v_arr.reshape(n_other, n_spatial)

        # High-speed unified C++ remapping SpMV (handling 1D, 2D, and multidimensional arrays)
        u_out_t, v_out_t = axis_py.vector_transform(self._W_u, self._W_v, flat_u.T, flat_v.T)

        u_out = u_out_t.T.reshape(other_dims_shape + self._dst_shape)
        v_out = v_out_t.T.reshape(other_dims_shape + self._dst_shape)

        if is_xarray:
            assert isinstance(u, xr.DataArray) and isinstance(v, xr.DataArray)
            target_coords: dict[Hashable, Any] = {}
            if isinstance(self._dst_geom, XarrayGeometry):
                target_coords.update(
                    (name, coord) for name, coord in self._dst_geom.ds.coords.items() if set(coord.dims).issubset(self._dst_dims)
                )
            elif isinstance(self._dst_geom, (RectilinearGrid, GaussianGrid)):
                target_coords["lat"] = self._dst_geom.lats
                target_coords["lon"] = self._dst_geom.lons
            elif isinstance(self._dst_geom, CurvilinearGrid):
                target_coords["lat"] = (self._dst_dims, self._dst_geom.lats)
                target_coords["lon"] = (self._dst_dims, self._dst_geom.lons)

            batch_dims = u.dims[: len(other_dims_shape)]
            dims = (*batch_dims, *self._dst_dims)
            u_coords = {name: coord for name, coord in u.coords.items() if set(coord.dims).issubset(batch_dims)}
            v_coords = {name: coord for name, coord in v.coords.items() if set(coord.dims).issubset(batch_dims)}
            u_da = xr.DataArray(u_out, coords={**u_coords, **target_coords}, dims=dims, name=u.name, attrs=u.attrs)
            v_da = xr.DataArray(v_out, coords={**v_coords, **target_coords}, dims=dims, name=v.name, attrs=v.attrs)
            return u_da, v_da

        return u_out, v_out
