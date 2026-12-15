# SPDX-License-Identifier: Apache-2.0
"""Dask-aware execution core: worker-local weight caches and array block helpers.

Provides the shared machinery behind ``Regridder``: a per-worker cache for
serialized AXIS matrices, validation of core-dimension chunking for blocked
apply, and a Dask worker plugin that installs weights once per worker instead
of shipping them with every task.
"""

import logging
import threading
import weakref
from typing import Any

import numpy as np

from . import axis_py

# Worker-local cache for sparse weight matrices to optimize Dask performance
_WORKER_CACHE: dict[Any, Any] = {}
_PLUGIN_CACHE: dict[Any, Any] = {}
_CSR_LOCK = threading.Lock()


def _ensure_csr(matrix: Any) -> None:
    if not matrix.is_csr:
        with _CSR_LOCK:
            if not matrix.is_csr:
                matrix.to_csr()


def _validate_core_dimension_chunks(data, core_dims, operation: str, input_name: str = "input") -> None:
    """Require each generalized-ufunc core dimension to be a single Dask chunk.

    The check relies only on xarray's ``chunksizes`` metadata and deliberately
    does not import Dask, so eager NumPy inputs keep Dask fully optional.
    """
    chunksizes = getattr(data, "chunksizes", None)
    if not chunksizes:
        return

    split_dimensions = {dim: tuple(chunksizes[dim]) for dim in core_dims if dim in chunksizes and len(chunksizes[dim]) > 1}
    if not split_dimensions:
        return

    details = ", ".join(f"{dim}={chunks}" for dim, chunks in split_dimensions.items())
    rechunk = ", ".join(f"'{dim}': -1" for dim in split_dimensions)
    raise ValueError(
        f"AXIS {operation} requires each core dimension of {input_name} to be a single Dask chunk; "
        f"found {details}. Rechunk explicitly before regridding, for example "
        f"data.chunk({{{rechunk}}}), and keep independent batch dimensions chunked."
    )


def _release_weight_cache(weights_key, total_key, clients):
    _WORKER_CACHE.pop(weights_key, None)
    _WORKER_CACHE.pop(total_key, None)
    for client, plugin_name in list(clients.items()):
        try:
            client.unregister_worker_plugin(plugin_name)
        except Exception:
            logging.getLogger("axis").debug("Could not unregister AXIS worker plugin %s", plugin_name, exc_info=True)


class _WeightLease:
    """Keep one generation's cache entries alive as long as a local task uses them."""

    def __init__(self, weights_key, matrix, total_weights, total_key):
        self.weights_key = weights_key
        self.total_key = total_key
        self._clients = weakref.WeakKeyDictionary()
        self._finalizer = weakref.finalize(self, _release_weight_cache, weights_key, total_key, self._clients)
        _WORKER_CACHE[weights_key] = matrix
        if total_key is not None:
            _WORKER_CACHE[total_key] = total_weights

    @classmethod
    def _from_key(cls, weights_key):
        # The driver owns the lease. Workers get their cache through the plugin.
        instance = cls.__new__(cls)
        instance.weights_key = weights_key
        return instance

    def __reduce__(self):
        return (self._from_key, (self.weights_key,))

    def __dask_tokenize__(self):
        return self.weights_key

    def release(self):
        """Release this driver generation even if tasks still hold its token."""
        self._finalizer()

    def register(self, client, plugin_name, weights_bytes, total_weights):
        if client not in self._clients:
            _register_weight_plugin(client, plugin_name, self.weights_key, weights_bytes, self.total_key, total_weights)
            self._clients[client] = plugin_name


def _register_weight_plugin(client, plugin_name, weights_key, weights_bytes, total_key=None, total_weights=None):
    """Install serialized AXIS weights through Dask's worker lifecycle API."""
    from distributed.diagnostics.plugin import WorkerPlugin

    class AxisWeightPlugin(WorkerPlugin):
        """Worker lifecycle hook that materializes AXIS weights in the worker cache."""

        def __init__(self, name, serialized_matrix, sum_key, sums):
            """Store the cache key, serialized matrix, and optional skipna sums."""
            self.name = name
            self.serialized_matrix = serialized_matrix
            self.sum_key = sum_key
            self.sums = sums

        def setup(self, worker):
            """Deserialize the matrix (and sums) into this worker's cache."""
            from axis import axis_py
            from axis.core import _PLUGIN_CACHE

            matrix = axis_py.Matrix.from_bytes(self.serialized_matrix)
            matrix.to_csr()
            _PLUGIN_CACHE[self.name] = matrix
            if self.sum_key is not None:
                _PLUGIN_CACHE[self.sum_key] = self.sums

        def teardown(self, worker):
            """Drop this plugin's cache entries when the plugin is removed."""
            from axis.core import _PLUGIN_CACHE

            _PLUGIN_CACHE.pop(self.name, None)
            if self.sum_key is not None:
                _PLUGIN_CACHE.pop(self.sum_key, None)

    plugin = AxisWeightPlugin(weights_key, weights_bytes, total_key, total_weights)
    register_plugin = getattr(client, "register_plugin", None)
    if register_plugin is not None:
        register_plugin(plugin, name=plugin_name)
    else:
        client.register_worker_plugin(plugin, name=plugin_name)


def _apply_weights_core(
    data_block: np.ndarray,
    weights_matrix,
    dims_source: tuple,
    shape_target: tuple,
    skipna: bool = False,
    total_weights: np.ndarray | None = None,
    na_thres: float = 1.0,
    weights_key: str | None = None,
) -> np.ndarray:
    """
    Apply regridding weights to a NumPy data block.

    Handles both standard regridding and NaN-aware re-normalization
    using AXIS's C++ SpMV execution path.
    """
    # Cache retrieval
    if isinstance(weights_matrix, _WeightLease):
        weights_matrix = weights_matrix.weights_key
    if isinstance(weights_matrix, str):
        weights_key = weights_matrix
        weights_matrix = _WORKER_CACHE.get(weights_key, _PLUGIN_CACHE.get(weights_key))

    if weights_matrix is None:
        raise RuntimeError(
            f"AXIS weights '{weights_key}' are unavailable in this process. Supported schedulers are "
            "synchronous, threads, and Dask Distributed. The local multiprocessing scheduler is not supported; "
            "use threads or install AXIS with the 'distributed' extra and compute with a Dask Client."
        )

    if isinstance(total_weights, str):
        tw_key = total_weights
        total_weights = _WORKER_CACHE.get(tw_key, _PLUGIN_CACHE.get(tw_key))
        if total_weights is None:
            raise RuntimeError(f"Total weights key '{tw_key}' not found in worker cache.")

    original_shape = data_block.shape
    n_source_dims = len(dims_source)
    spatial_shape = original_shape[len(original_shape) - n_source_dims :]
    other_dims_shape = original_shape[: len(original_shape) - n_source_dims]
    n_spatial = int(np.prod(spatial_shape))
    n_other = int(np.prod(other_dims_shape))

    # Reshape to 2D (other x spatial)
    flat_data = data_block.reshape(n_other, n_spatial)

    if n_spatial == 0 or n_other == 0:
        new_shape = other_dims_shape + shape_target
        return np.full(new_shape, np.nan, dtype=data_block.dtype)

    if flat_data.dtype not in (np.float32, np.float64):
        flat_data = flat_data.astype(np.float64, copy=False)

    # Transposing a C-contiguous block already gives the native LayoutLeft view.
    flat_data_t = flat_data.T
    if not flat_data_t.flags.f_contiguous or not flat_data_t.flags.aligned:
        flat_data_t = np.require(flat_data_t, requirements=["F", "A"])
    _ensure_csr(weights_matrix)
    if skipna:
        result_t = axis_py.nan_batch_apply(weights_matrix, flat_data_t, na_thres)
    else:
        result_t = axis_py.batch_apply(weights_matrix, flat_data_t)

    return result_t.T.reshape(other_dims_shape + shape_target).astype(data_block.dtype, copy=False)
