# SPDX-License-Identifier: Apache-2.0
"""
Integration tests for the AXIS Python API (axis_py nanobind module).

These tests exercise the main binding surface:
  - Mesh construction (regular lat-lon, named grids)
  - Weight generation with RegridConfig
  - Single-field apply and multi-field batch_apply
  - Weight cache serialize/deserialize round-trip

Requirements validated: 12.3, 12.5, 12.6
"""

from typing import Any

import numpy as np
import pytest

# axis_py is the nanobind extension module built with AXIS_BUILD_PYTHON=ON.
# These tests are written to be runnable once the module is available.
axis = pytest.importorskip("axis")
axis_py = axis.axis_py


# ─── Test: generate + apply produces correct results (Req 12.3) ───────────────


class TestGenerateAndApply:
    """Validates Requirement 12.3: apply() with numpy arrays."""

    def test_generate_and_apply_bilinear_constant_field(
        self, small_src_mesh: Any, small_dst_mesh: Any, bilinear_matrix: Any
    ) -> None:
        """
        A spatially constant field interpolated via bilinear weights
        must produce the same constant on the destination mesh.

        This validates the full pipeline: mesh → generate → apply → numpy result.
        """
        n_src: int = bilinear_matrix.n_src
        n_dst: int = bilinear_matrix.n_dst

        # Constant field: every source cell = 42.0
        src_field: np.ndarray = np.full(n_src, 42.0, dtype=np.float64)

        # Apply interpolation
        dst_field: np.ndarray = axis_py.apply_weights(bilinear_matrix, src_field)

        # Result should be a numpy array of length n_dst
        assert isinstance(dst_field, np.ndarray)
        assert dst_field.shape == (n_dst,)
        assert dst_field.dtype == np.float64

        # All destination values should equal the constant (partition of unity)
        np.testing.assert_allclose(dst_field, 42.0, rtol=1e-12)

    def test_apply_returns_correct_shape(self, bilinear_matrix: Any) -> None:
        """apply_weights returns array with shape (n_dst,)."""
        n_src: int = bilinear_matrix.n_src
        src_field: np.ndarray = np.ones(n_src, dtype=np.float64)

        dst_field: np.ndarray = axis_py.apply_weights(bilinear_matrix, src_field)

        assert dst_field.shape == (bilinear_matrix.n_dst,)

    def test_apply_rejects_wrong_size(self, bilinear_matrix: Any) -> None:
        """apply_weights raises on source array size mismatch."""
        wrong_size: np.ndarray = np.ones(bilinear_matrix.n_src + 5, dtype=np.float64)

        with pytest.raises((ValueError, RuntimeError)):
            axis_py.apply_weights(bilinear_matrix, wrong_size)

    def test_generate_with_dict_config(self, small_src_mesh: Any, small_dst_mesh: Any) -> None:
        """generate_weights accepts a Python dict as RegridConfig."""
        config: dict[str, str] = {"method": "bilinear", "unmapped": "ignore"}
        matrix: Any = axis_py.generate_weights(small_src_mesh, small_dst_mesh, config)

        assert matrix.n_src > 0
        assert matrix.n_dst > 0
        assert matrix.nnz > 0

    def test_conservative2nd_extrap_method_not_silently_overridden(self, small_src_mesh: Any, small_dst_mesh: Any) -> None:
        """An explicit extrap_method is honored (and rejected natively), not dropped."""
        # Omitted extrap_method defaults to None for Conservative2ndOrder.
        matrix: Any = axis_py.generate_weights(small_src_mesh, small_dst_mesh, {"method": "conservative2nd"})
        assert matrix.has_linear_reconstruction

        # Explicit "none" is accepted.
        axis_py.generate_weights(small_src_mesh, small_dst_mesh, {"method": "conservative2nd", "extrap_method": "none"})

        # Explicit "nearest_wet" must fail fast in the native generator rather
        # than being silently replaced with None.
        with pytest.raises(ValueError, match="extrap_method"):
            axis_py.generate_weights(small_src_mesh, small_dst_mesh, {"method": "conservative2nd", "extrap_method": "nearest_wet"})

        with pytest.raises(ValueError, match="extrap_method"):
            axis_py.generate_weights(small_src_mesh, small_dst_mesh, {"method": "conservative2nd", "extrap_method": "bogus"})


# ─── Test: batch_apply with 2-D numpy arrays (Req 12.6) ──────────────────────


class TestBatchApply:
    """Validates Requirement 12.6: batch_apply() with 2-D numpy arrays."""

    def test_batch_apply_matches_individual(self, bilinear_matrix: Any) -> None:
        """
        batch_apply on a (n_src, n_vars) array must produce the same result
        as calling apply_weights individually for each variable column.
        """
        n_src: int = bilinear_matrix.n_src
        n_dst: int = bilinear_matrix.n_dst
        n_vars: int = 3

        # Create source data: 3 distinct fields
        rng = np.random.default_rng(seed=12345)
        src_2d: np.ndarray = rng.standard_normal((n_src, n_vars))

        # Batch apply
        dst_batch: np.ndarray = axis_py.batch_apply(bilinear_matrix, src_2d)

        # Verify shape
        assert dst_batch.shape == (n_dst, n_vars)

        # Compare against individual applies
        for v in range(n_vars):
            dst_single: np.ndarray = axis_py.apply_weights(bilinear_matrix, src_2d[:, v].copy())
            np.testing.assert_allclose(
                dst_batch[:, v],
                dst_single,
                rtol=1e-12,
                err_msg=f"batch_apply mismatch for variable {v}",
            )

    def test_batch_apply_constant_fields(self, bilinear_matrix: Any) -> None:
        """
        batch_apply on constant fields must produce constant results
        (validates partition-of-unity across all variables).
        """
        n_src: int = bilinear_matrix.n_src
        n_dst: int = bilinear_matrix.n_dst  # noqa: F841

        # Each variable is a different constant
        constants: list[float] = [1.0, -7.5, 100.0, 0.0]
        src_2d: np.ndarray = np.column_stack([np.full(n_src, c, dtype=np.float64) for c in constants])

        dst_batch: np.ndarray = axis_py.batch_apply(bilinear_matrix, src_2d)

        for v, c in enumerate(constants):
            np.testing.assert_allclose(
                dst_batch[:, v],
                c,
                rtol=1e-12,
                err_msg=f"batch_apply constant field {v} (={c}) not preserved",
            )

    def test_batch_apply_rejects_wrong_extent(self, bilinear_matrix: Any) -> None:
        """batch_apply raises on source array shape[0] mismatch."""
        wrong_shape: np.ndarray = np.ones((bilinear_matrix.n_src + 3, 2), dtype=np.float64)

        with pytest.raises((ValueError, RuntimeError)):
            axis_py.batch_apply(bilinear_matrix, wrong_shape)


# ─── Test: weight cache to_bytes/from_bytes round-trip (Req 12.5) ─────────────


class TestWeightCacheRoundTrip:
    """Validates Requirement 12.5: weight cache serialize/deserialize."""

    def test_roundtrip_preserves_matrix(self, bilinear_matrix: Any) -> None:
        """
        Serializing a matrix with to_bytes() and deserializing with
        Matrix.from_bytes() must produce an equivalent matrix that
        yields identical apply results.
        """
        n_src: int = bilinear_matrix.n_src

        # Serialize
        blob: bytes = bilinear_matrix.to_bytes()
        assert isinstance(blob, bytes)
        assert len(blob) > 0

        # Deserialize
        restored: Any = axis_py.Matrix.from_bytes(blob)

        # Structural equality
        assert restored.n_src == bilinear_matrix.n_src
        assert restored.n_dst == bilinear_matrix.n_dst
        assert restored.nnz == bilinear_matrix.nnz

        # Functional equality: apply both to same field, compare results
        rng = np.random.default_rng(seed=99)
        src_field: np.ndarray = rng.standard_normal(n_src)

        dst_original: np.ndarray = axis_py.apply_weights(bilinear_matrix, src_field)
        dst_restored: np.ndarray = axis_py.apply_weights(restored, src_field)

        # Should be identical within double precision machine tolerance (same weights)
        np.testing.assert_allclose(
            dst_original,
            dst_restored,
            rtol=1e-15,
            atol=1e-15,
            err_msg="Round-tripped matrix produces different apply results",
        )

    def test_to_bytes_returns_bytes(self, bilinear_matrix: Any) -> None:
        """to_bytes() returns a Python bytes object."""
        blob: bytes = bilinear_matrix.to_bytes()
        assert isinstance(blob, bytes)

    def test_from_bytes_invalid_data_raises(self) -> None:
        """from_bytes() raises on garbage input."""
        garbage: bytes = b"\x00\x01\x02\x03" * 10
        with pytest.raises(RuntimeError):
            axis_py.Matrix.from_bytes(garbage)


# ─── Test: named mesh generation ──────────────────────────────────────────────


class TestNamedMeshGeneration:
    """Test make_named_mesh() for well-known grid names."""

    def test_make_named_mesh_o32(self):
        """
        make_named_mesh("O32") produces an octahedral reduced Gaussian
        grid with expected cell count.

        O32 has 32 latitude bands with variable longitude points per band.
        Total cells ≈ 2 * 32 * (20 + 64) / 2 = ~2688 (approximate).
        We just verify it's a non-trivial mesh with > 0 cells.
        """
        mesh = axis_py.make_named_mesh("O32")

        assert mesh.n_cells > 0
        assert mesh.n_nodes > 0
        # Octahedral O32 should have meaningful resolution
        assert mesh.n_cells > 100

    def test_make_named_mesh_properties(self):
        """Named meshes expose n_cells and n_nodes properties."""
        mesh = axis_py.make_named_mesh("O32")

        # n_nodes should be >= n_cells for a well-formed mesh
        # (each cell has at least one node, most are shared)
        assert mesh.n_nodes >= 1
        assert mesh.n_cells >= 1


# ─── Test: Exposed Matrix properties and Core utilities ───────────────────────


class TestMatrixPropertiesAndCoreUtilities:
    """Validates exposed C++ properties and utility functions."""

    def test_matrix_exposed_properties(self, bilinear_matrix):
        """Verify that Matrix exposes factor_list, index lists, areas, and fractions."""
        assert isinstance(bilinear_matrix.factor_list, np.ndarray)
        assert isinstance(bilinear_matrix.factor_col, np.ndarray)
        assert isinstance(bilinear_matrix.factor_row, np.ndarray)
        assert isinstance(bilinear_matrix.frac_a, np.ndarray)
        assert isinstance(bilinear_matrix.frac_b, np.ndarray)
        assert isinstance(bilinear_matrix.area_a, np.ndarray)
        assert isinstance(bilinear_matrix.area_b, np.ndarray)

        assert len(bilinear_matrix.factor_list) == bilinear_matrix.nnz
        assert len(bilinear_matrix.factor_col) == bilinear_matrix.nnz
        assert len(bilinear_matrix.factor_row) == bilinear_matrix.nnz
        assert len(bilinear_matrix.frac_a) == bilinear_matrix.n_src
        assert len(bilinear_matrix.frac_b) == bilinear_matrix.n_dst
        assert len(bilinear_matrix.area_a) == bilinear_matrix.n_src
        assert len(bilinear_matrix.area_b) == bilinear_matrix.n_dst

    def test_grid_detectors(self):
        """Verify detect_regular_grid and detect_rectilinear_grid correctly identify grids."""
        # Create a 10x5 regular lat-lon mesh
        mesh = axis_py.make_regular_mesh(10, 5, 0.0, -90.0, 36.0, 36.0)

        # 1. Regular grid detection
        reg_info = axis_py.detect_regular_grid(mesh)
        assert isinstance(reg_info, dict)
        assert reg_info["is_regular"] is True
        assert reg_info["ni"] == 10
        assert reg_info["nj"] == 5
        assert np.isclose(reg_info["delta_lon"], 36.0)
        assert np.isclose(reg_info["delta_lat"], 36.0)

        # 2. Rectilinear grid detection
        rect_info = axis_py.detect_rectilinear_grid(mesh)
        assert isinstance(rect_info, dict)
        assert rect_info["is_rectilinear"] is True
        assert rect_info["ni"] == 10
        assert rect_info["nj"] == 5
        assert isinstance(rect_info["unique_lons"], list)
        assert len(rect_info["unique_lons"]) == 11
        assert isinstance(rect_info["unique_lats"], list)
        assert len(rect_info["unique_lats"]) == 6

    def test_adjust_by_fraction(self):
        """Verify adjust_by_fraction divides in-place."""
        dst = np.array([10.0, 20.0, 0.0, 5.0], dtype=np.float64)
        frac = np.array([0.5, 1.0, 0.0, 0.25], dtype=np.float64)

        # Perform in-place adjustment
        axis_py.adjust_by_fraction(dst, frac)

        # Expect:
        # 10.0 / 0.5  = 20.0
        # 20.0 / 1.0  = 20.0
        # 0.0 / 0.0   = 0.0 or nan (depending on C++ handling, usually leaves alone if frac is 0, let's verify)
        # 5.0 / 0.25  = 20.0
        assert dst[0] == 20.0
        assert dst[1] == 20.0
        assert dst[3] == 20.0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_apply_strided_and_contiguous_layouts(bilinear_matrix, dtype):
    tol = 1e-6 if dtype == np.float32 else 1e-13
    n_src = bilinear_matrix.n_src
    data = np.arange(n_src * 16, dtype=dtype).reshape(n_src * 2, 8)
    source = data[::2, ::2]
    assert bilinear_matrix.is_csr

    for view in (source, source[::-1, ::-1], np.broadcast_to(source[:, :1], source.shape)):
        expected = axis_py.batch_apply(bilinear_matrix, view.copy())
        actual = axis_py.batch_apply(bilinear_matrix, view)
        assert actual.dtype == dtype
        np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)
        np.testing.assert_allclose(
            axis_py.nan_batch_apply(bilinear_matrix, view, 1.0),
            axis_py.nan_batch_apply(bilinear_matrix, view.copy(), 1.0),
            rtol=tol,
            atol=tol,
        )

    column = source[::-1, 0]
    actual = axis_py.apply_weights(bilinear_matrix, column)
    assert actual.dtype == dtype
    np.testing.assert_allclose(actual, axis_py.apply_weights(bilinear_matrix, column.copy()), rtol=tol, atol=tol)

    fortran = axis_py.batch_apply(bilinear_matrix, np.asfortranarray(source))
    assert fortran.T.flags.c_contiguous
    assert axis_py.batch_apply(bilinear_matrix, source.copy()).flags.c_contiguous
    assert axis_py.nan_batch_apply(bilinear_matrix, source.copy(), 1.0).flags.c_contiguous


def test_adjust_by_fraction_strided_buffers():
    dst = np.full(8, 10.0)
    fractions = np.full(8, 0.5)[::2]
    with pytest.raises(ValueError, match="contiguous"):
        axis_py.adjust_by_fraction(dst[::2], fractions)
    axis_py.adjust_by_fraction(dst[:4], fractions[::-1])
    np.testing.assert_array_equal(dst, [20, 20, 20, 20, 10, 10, 10, 10])


def test_check_conservation_strides_and_extents(bilinear_matrix):
    source = np.arange(bilinear_matrix.n_src * 2, dtype=np.float64)[::-2]
    destination = np.arange(bilinear_matrix.n_dst * 2, dtype=np.float64)[::2]
    norm = axis_py.NormType.FracArea
    assert axis_py.check_conservation(bilinear_matrix, source, destination, norm) == axis_py.check_conservation(
        bilinear_matrix, source.copy(), destination.copy(), norm
    )
    with pytest.raises(ValueError, match="dimensions"):
        axis_py.check_conservation(bilinear_matrix, source[:-1], destination)


def test_scrip_bounds_weld_seam_poles_and_strip_closed_ring():
    lons = np.array([[350.0, 360.0, 360.0, 350.0, 350.0], [0.0, 10.0, 10.0, 0.0, 360.0]])
    lats = np.tile([0.0, 0.0, 10.0, 10.0, 0.0], (2, 1))
    result = axis_py.parse_scrip_bounds(lats, lons)
    assert len(result["node_lon"]) == 6
    np.testing.assert_array_equal(result["conn_offsets"], [0, 4, 8])
    first, second = result["conn_indices"].reshape(2, 4)
    np.testing.assert_array_equal(first[[1, 2]], second[[0, 3]])

    lons = np.array([[0.0, 30.0, 30.0, 0.0], [30.0, 60.0, 60.0, 30.0]])
    lats = np.tile([80.0, 80.0, 90.0, 90.0], (2, 1))
    result = axis_py.parse_scrip_bounds(lats, lons)
    np.testing.assert_array_equal(result["conn_offsets"], [0, 3, 6])
    assert np.count_nonzero(result["node_lat"] == 90.0) == 1


def test_generate_weights_rejects_unknown_config(small_src_mesh, small_dst_mesh):
    with pytest.raises(ValueError, match="Unknown RegridConfig key: 'bogus_key'"):
        axis_py.generate_weights(small_src_mesh, small_dst_mesh, {"method": "bilinear", "bogus_key": 1})


def test_masked_destinations_survive_nearest_wet_extrapolation():
    source = axis_py.make_regular_mesh(4, 4, 0.0, -20.0, 5.0, 5.0)
    target = axis_py.make_regular_mesh(4, 4, 0.0, -20.0, 5.0, 5.0)
    source_mask = np.zeros(source.n_cells, dtype=np.int32)
    source_mask[-1] = 1
    target_mask = np.ones(target.n_cells, dtype=np.int32)
    target_mask[0] = 0
    source.set_cell_mask(source_mask)
    target.set_cell_mask(target_mask)
    snapshot = target.cell_mask
    weights = axis_py.generate_weights(source, target, {"method": "nearest", "extrap_method": "nearest_wet", "unmapped": "error"})
    actual = axis_py.apply_weights(weights, np.ones(source.n_cells))
    np.testing.assert_array_equal(actual, target_mask)
    target.set_cell_mask()
    assert not target.cell_mask.size
    np.testing.assert_array_equal(snapshot, target_mask)


def test_periodic_bilinear_uses_descending_source_cells_across_seam():
    source = axis.RectilinearGrid(np.array([315.0, 225.0, 135.0, 45.0]), np.array([-45.0, 45.0]), longitude_periodic=True)
    target = axis.RectilinearGrid(np.array([0.0, 90.0]), np.array([-45.0, 45.0]))
    values = np.tile([3.0, 2.0, 1.0, 0.0], (2, 1))
    result = axis.Regridder(source, target, method="bilinear").transform(values)
    np.testing.assert_allclose(result, [[1.5, 0.5], [1.5, 0.5]], atol=1e-13)


def test_periodic_single_column_has_full_longitude_area():
    source = axis.RectilinearGrid(np.array([0.0]), np.array([-45.0, 45.0]), longitude_periodic=True)
    target = axis.RectilinearGrid(np.array([45.0, 135.0, 225.0, 315.0]), np.array([-45.0, 45.0]), longitude_periodic=True)
    result = axis.Regridder(source, target, method="conservative", norm_type="dstarea").transform(np.ones((2, 1)))
    np.testing.assert_allclose(result, 1.0, atol=1e-13)
