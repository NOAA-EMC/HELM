# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
import xarray as xr

# Ensure dask and scipy are optionally importable for advanced tests
try:
    import dask.array as da

    DASK_AVAILABLE = True
except ImportError:
    DASK_AVAILABLE = False

try:
    import scipy.sparse  # noqa: F401

    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

import axis
from axis import axis_py

PROJ_AVAILABLE = getattr(axis_py, "HAVE_PROJ", False)


@pytest.fixture
def sample_grids():
    """Create simple source (10x5) and destination (20x10) xarray regular grids."""
    src_lons = np.linspace(0.0, 360.0, 10, endpoint=False)
    src_lats = np.linspace(-90.0, 90.0, 5)

    dst_lons = np.linspace(0.0, 360.0, 20, endpoint=False)
    dst_lats = np.linspace(-90.0, 90.0, 10)

    ds_in = xr.Dataset(
        {
            "lon": (["lon"], src_lons),
            "lat": (["lat"], src_lats),
        }
    )

    ds_out = xr.Dataset(
        {
            "lon": (["lon"], dst_lons),
            "lat": (["lat"], dst_lats),
        }
    )

    return ds_in, ds_out


def test_regridder_eager_numpy(sample_grids):
    """Verify that axis.Regridder works on eager NumPy-backed DataArrays."""
    ds_in, ds_out = sample_grids

    # Create simple cosine field: cos(lat) * cos(lon)
    lon_grid, lat_grid = np.meshgrid(ds_in["lon"], ds_in["lat"])
    field = np.cos(np.radians(lat_grid)) * np.cos(np.radians(lon_grid))

    da_in = xr.DataArray(
        field,
        coords={"lat": ds_in["lat"], "lon": ds_in["lon"]},
        dims=["lat", "lon"],
        name="temperature",
    )

    # Initialize and call regridder
    regridder = axis.Regridder(ds_in, ds_out, method="bilinear")
    da_out = regridder(da_in)

    assert da_out.dims == ("lat", "lon")
    assert da_out.shape == (10, 20)
    assert da_out.name == "temperature"
    assert "lat" in da_out.coords
    assert "lon" in da_out.coords

    # Verify constant field is preserved (partition of unity)
    const_da = xr.DataArray(np.full(da_in.shape, 5.0), coords=da_in.coords, dims=da_in.dims)
    const_out = regridder(const_da)
    np.testing.assert_allclose(const_out.values, 5.0, rtol=1e-12)


@pytest.mark.skipif(not DASK_AVAILABLE, reason="Dask array not available")
def test_regridder_lazy_dask(sample_grids):
    """Verify that axis.Regridder works on lazy Dask-backed DataArrays with batch dimensions."""
    ds_in, ds_out = sample_grids

    # Create a lazy Dask-backed DataArray with 2 time steps
    lazy_data = da.ones((2, 5, 10), chunks=(1, 5, 10))
    da_in = xr.DataArray(
        lazy_data,
        coords={"time": [0, 1], "lat": ds_in["lat"], "lon": ds_in["lon"]},
        dims=["time", "lat", "lon"],
        name="precipitation",
    )

    regridder = axis.Regridder(ds_in, ds_out, method="bilinear")
    da_out = regridder(da_in)

    # Verify that the output array is ALSO a lazy Dask array (has not been eagerly computed)
    assert hasattr(da_out.data, "dask")
    assert da_out.dims == ("time", "lat", "lon")
    assert da_out.shape == (2, 10, 20)

    # Eagerly compute the lazy array and verify values
    computed = da_out.compute()
    assert isinstance(computed.data, np.ndarray)
    np.testing.assert_allclose(computed.values, 1.0, rtol=1e-12)


def test_regridder_accessor(sample_grids):
    """Verify that xarray datasets and dataarrays can be regridded via the .axis accessor."""
    ds_in, ds_out = sample_grids

    da_in = xr.DataArray(
        np.ones((5, 10)),
        coords={"lat": ds_in["lat"], "lon": ds_in["lon"]},
        dims=["lat", "lon"],
        name="temperature",
    )

    # 1. Test DataArray accessor: da.axis.to(ds_out)
    da_out = da_in.axis.to(ds_out, method="bilinear")
    assert da_out.shape == (10, 20)
    assert da_out.name == "temperature"
    np.testing.assert_allclose(da_out.values, 1.0, rtol=1e-12)

    # 2. Test Dataset accessor: ds.axis.to(ds_out)
    ds_in_vars = xr.Dataset({"temperature": da_in})
    ds_out_vars = ds_in_vars.axis.to(ds_out, method="bilinear")
    assert "temperature" in ds_out_vars.data_vars
    assert ds_out_vars["temperature"].shape == (10, 20)
    np.testing.assert_allclose(ds_out_vars["temperature"].values, 1.0, rtol=1e-12)


def test_regridder_methods(sample_grids):
    """Verify that the regridder supports all core interpolation methods."""
    ds_in, ds_out = sample_grids

    da_in = xr.DataArray(
        np.ones((5, 10)),
        coords={"lat": ds_in["lat"], "lon": ds_in["lon"]},
        dims=["lat", "lon"],
    )

    methods = ["nearest", "bicubic", "conservative"]
    for method in methods:
        regridder = axis.Regridder(ds_in, ds_out, method=method)
        da_out = regridder(da_in)
        assert da_out.shape == (10, 20)
        # Verify that non-boundary cells are exactly 1.0 (unmapped polar cells may be 0.0)
        np.testing.assert_allclose(da_out.values[1:-1, :], 1.0, rtol=1e-12)


def test_regridder_skipna(sample_grids):
    """Verify NaN-aware re-normalization with skipna=True."""
    ds_in, ds_out = sample_grids

    # Create input field with a NaN cell
    field = np.ones((5, 10))
    field[2, 3] = np.nan  # Insert NaN in the center

    da_in = xr.DataArray(field, coords={"lat": ds_in["lat"], "lon": ds_in["lon"]}, dims=["lat", "lon"])

    # Eager path: bilinear with skipna=True
    regridder = axis.Regridder(ds_in, ds_out, method="bilinear", skipna=True)
    da_out = regridder(da_in)

    # Ensure that cells overlapping the NaN are re-normalized and not masked as NaN
    # (Only cells with 100% NaN contribution will be NaN if na_thres=1.0)
    assert not np.all(np.isnan(da_out.values))

    # Verify that points far from NaN are still exactly 1.0
    np.testing.assert_allclose(da_out.values[0, 0], 1.0, rtol=1e-12)


def test_regridder_unstructured_mpas():
    """Verify that unstructured MPAS-style Voronoi datasets parse and regrid correctly."""
    # Define simple MPAS mesh
    n_cells = 4
    n_vertices = 6  # noqa: F841

    # 4 cell centroids
    cell_lon = np.array([10.0, 20.0, 10.0, 20.0])
    cell_lat = np.array([10.0, 10.0, 20.0, 20.0])

    # 6 vertices
    lat_vertex = np.array([5.0, 15.0, 25.0, 5.0, 15.0, 25.0])
    lon_vertex = np.array([5.0, 5.0, 5.0, 25.0, 25.0, 25.0])

    # 4 triangular/quad cells
    vertices_on_cell = np.array([[1, 2, 5, 4], [4, 5, 6, 0], [2, 3, 6, 5], [0, 0, 0, 0]])

    ds_in = xr.Dataset(
        {
            "latVertex": (["nVertices"], lat_vertex),
            "lonVertex": (["nVertices"], lon_vertex),
            "verticesOnCell": (["nCells", "maxVertices"], vertices_on_cell),
            "latCell": (["nCells"], cell_lat),
            "lonCell": (["nCells"], cell_lon),
            "nEdgesOnCell": (["nCells"], [4, 3, 3, 0]),
            "temperature": (["nCells"], np.ones(n_cells)),
        }
    )

    # Destination regular grid
    ds_out = xr.Dataset(
        {
            "lon": (["lon"], [15.0]),
            "lat": (["lat"], [15.0]),
        }
    )

    regridder = axis.Regridder(ds_in, ds_out, method="nearest")
    da_out = regridder(ds_in["temperature"])

    assert da_out.dims == ("lat", "lon")
    assert da_out.shape == (1, 1)
    np.testing.assert_allclose(da_out.values, 1.0, rtol=1e-12)


def test_regridder_mpas_hex():
    """Verify that MPAS meshes with hexagons and pentagons regrid correctly with cell-centered remapping."""
    n_cells = 2  # noqa: F841
    n_vertices = 7  # noqa: F841

    # 7 vertices
    lat_vertex = np.array([10.0, 10.0, 15.0, 20.0, 20.0, 15.0, 12.0])
    lon_vertex = np.array([10.0, 20.0, 25.0, 20.0, 10.0, 5.0, 15.0])

    # 2 cells (hexagon and pentagon)
    vertices_on_cell = np.array(
        [
            [1, 2, 3, 4, 5, 6],  # Hexagon (6 edges)
            [1, 2, 4, 7, 6, 0],  # Pentagon (5 edges, padded with 0)
        ]
    )

    ds_in = xr.Dataset(
        {
            "latVertex": (["nVertices"], lat_vertex),
            "lonVertex": (["nVertices"], lon_vertex),
            "verticesOnCell": (["nCells", "maxVertices"], vertices_on_cell),
            "latCell": (["nCells"], [15.0, 14.0]),
            "lonCell": (["nCells"], [15.0, 13.0]),
            "nEdgesOnCell": (["nCells"], [6, 5]),
            "temperature": (["nCells"], np.array([25.0, 30.0])),
        }
    )

    # Destination regular grid
    ds_out = xr.Dataset(
        {
            "lon": (["lon"], [15.0]),
            "lat": (["lat"], [15.0]),
        }
    )

    regridder = axis.Regridder(ds_in, ds_out, method="nearest")
    da_out = regridder(ds_in["temperature"])

    assert da_out.dims == ("lat", "lon")
    assert da_out.shape == (1, 1)
    np.testing.assert_allclose(da_out.values, 25.0, rtol=1e-12)


def test_regridder_curvilinear_2d():
    """Verify that general 2D curvilinear grids (without LCC) parse and regrid correctly."""
    # Build 2D curvilinear coordinates
    lons = np.array([[10.0, 20.0], [10.0, 20.0]])
    lats = np.array([[10.0, 10.0], [20.0, 20.0]])

    ds_in = xr.Dataset(
        {
            "lon": (["y", "x"], lons),
            "lat": (["y", "x"], lats),
            "temperature": (["y", "x"], np.array([[10.0, 20.0], [30.0, 40.0]])),
        }
    )

    # Destination regular grid
    ds_out = xr.Dataset(
        {
            "lon": (["lon"], [11.0]),
            "lat": (["lat"], [11.0]),
        }
    )

    regridder = axis.Regridder(ds_in, ds_out, method="nearest")
    da_out = regridder(ds_in["temperature"])

    assert da_out.dims == ("lat", "lon")
    assert da_out.shape == (1, 1)
    np.testing.assert_allclose(da_out.values, 10.0, rtol=1e-12)


def test_regridder_cubed_sphere_3d():
    """Verify that 3D cubed-sphere grids (ntiles, ny, nx) parse and regrid correctly."""
    # Build 3D coordinates representing 6 tiles of size 2x2
    ntiles = 6
    ny, nx = 2, 2
    lons = np.zeros((ntiles, ny, nx))
    lats = np.zeros((ntiles, ny, nx))

    for t in range(ntiles):
        lons[t] = np.array([[10.0, 20.0], [10.0, 20.0]]) + t * 40.0
        lats[t] = np.array([[10.0, 10.0], [20.0, 20.0]])

    ds_in = xr.Dataset(
        {
            "lon": (["tile", "y", "x"], lons),
            "lat": (["tile", "y", "x"], lats),
            "temperature": (["tile", "y", "x"], np.ones((ntiles, ny, nx)) * 42.0),
        }
    )

    # Destination regular grid
    ds_out = xr.Dataset(
        {
            "lon": (["lon"], [55.0]),
            "lat": (["lat"], [15.0]),
        }
    )

    regridder = axis.Regridder(ds_in, ds_out, method="nearest")
    da_out = regridder(ds_in["temperature"])

    assert da_out.dims == ("lat", "lon")
    assert da_out.shape == (1, 1)
    np.testing.assert_allclose(da_out.values, 42.0, rtol=1e-12)


@pytest.mark.skipif(not PROJ_AVAILABLE, reason="axis_py built without PROJ (AXIS_ENABLE_PROJ=OFF)")
def test_regridder_projected_lcc():
    """Verify that regional Lambert Conformal projected datasets parse and regrid correctly."""
    # Build 2D curvilinear coordinates with standard grid_mapping metadata
    lons = np.array([[260.0, 261.0], [260.0, 261.0]])
    lats = np.array([[30.0, 30.0], [31.0, 31.0]])

    ds_in = xr.Dataset(
        {
            "lon": (["y", "x"], lons),
            "lat": (["y", "x"], lats),
            "temperature": (["y", "x"], np.ones((2, 2))),
            "lambert_conformal_conic": ([], 0),
        }
    )
    ds_in["lambert_conformal_conic"].attrs = {"grid_mapping_name": "lambert_conformal_conic"}
    ds_in["temperature"].attrs = {"grid_mapping": "lambert_conformal_conic"}

    ds_out = xr.Dataset(
        {
            "lon": (["lon"], [260.5]),
            "lat": (["lat"], [30.5]),
        }
    )

    regridder = axis.Regridder(ds_in, ds_out, method="bilinear")
    da_out = regridder(ds_in["temperature"])

    assert da_out.shape == (1, 1)
    np.testing.assert_allclose(da_out.values, 1.0, rtol=1e-12)


def test_regridder_sutherland_approximation(sample_grids):
    """Verify that the regridder supports Sutherland-Hodgman flat planar clipping via line_type='cartesian'."""
    ds_in, ds_out = sample_grids
    da_in = xr.DataArray(
        np.ones((5, 10)),
        coords={"lat": ds_in["lat"], "lon": ds_in["lon"]},
        dims=["lat", "lon"],
    )

    # Initialize conservative regridder with Cartesian flat-plane clipping
    regridder = axis.Regridder(ds_in, ds_out, method="conservative", line_type="cartesian")
    da_out = regridder(da_in)

    assert da_out.shape == (10, 20)
    # Verify that non-boundary cells are exactly 1.0 (unmapped polar cells may be 0.0)
    np.testing.assert_allclose(da_out.values[1:-1, :], 1.0, rtol=1e-12)


def test_regridder_errors(sample_grids):
    """Verify that the regridder correctly rejects invalid inputs and raises exceptions."""
    ds_in, ds_out = sample_grids

    # 1. Invalid method name
    with pytest.raises(ValueError):
        axis.Regridder(ds_in, ds_out, method="invalid_method_name")

    # 2. Passing invalid array types to __call__
    regridder = axis.Regridder(ds_in, ds_out, method="bilinear")
    with pytest.raises(TypeError):
        regridder("not_an_xarray_object")

    # 4. Invalid line_type name
    with pytest.raises(ValueError):
        axis.Regridder(ds_in, ds_out, method="conservative", line_type="invalid_line_type")

    # 3. Missing latitude coordinates in dataset
    bad_ds = xr.Dataset({"lon": ds_in["lon"]})  # No lat coordinate!
    with pytest.raises(KeyError):
        axis.Regridder(bad_ds, ds_out, method="bilinear")


def test_regridder_save_and_reuse_weights(sample_grids, tmp_path):
    """Verify that regridding weights can be serialized to a file and loaded/reused successfully."""
    ds_in, ds_out = sample_grids
    da_in = xr.DataArray(
        np.ones((len(ds_in["lat"]), len(ds_in["lon"]))),
        coords={"lat": ds_in["lat"], "lon": ds_in["lon"]},
        dims=["lat", "lon"],
    )

    # 1. Instantiate, run, and save weights to a temporary file
    regridder_gen = axis.Regridder(ds_in, ds_out, method="bilinear")
    assert regridder_gen._weights_matrix.is_csr
    da_out_gen = regridder_gen(da_in)

    weights_path = tmp_path / "weights.bin"
    regridder_gen.to_file(str(weights_path))
    assert weights_path.exists()

    # 2. Instantiate a brand new regridder using the saved weights file (skips generation)
    regridder_loaded = axis.Regridder(ds_in, ds_out, weights_file=str(weights_path))
    assert regridder_loaded._weights_matrix.is_csr
    da_out_loaded = regridder_loaded(da_in)

    # 3. Assert results are mathematically identical
    np.testing.assert_allclose(da_out_loaded.values, da_out_gen.values, rtol=1e-15, atol=1e-15)


def test_regridder_esmf_weights_roundtrip(sample_grids, tmp_path):
    """Verify that regridding weights can be written as an ESMF netCDF file and re-loaded successfully."""
    ds_in, ds_out = sample_grids
    da_in = xr.DataArray(
        np.ones((len(ds_in["lat"]), len(ds_in["lon"]))),
        coords={"lat": ds_in["lat"], "lon": ds_in["lon"]},
        dims=["lat", "lon"],
    )

    regridder_gen = axis.Regridder(ds_in, ds_out, method="bilinear")
    assert regridder_gen._weights_matrix.is_csr
    da_out_gen = regridder_gen(da_in)

    esmf_path = tmp_path / "esmf_weights.nc"
    regridder_gen.to_esmf(str(esmf_path))
    assert esmf_path.exists()

    # Re-load from ESMF weight file
    regridder_loaded = axis.Regridder.from_esmf(str(esmf_path), ds_in, ds_out)
    assert regridder_loaded._weights_matrix.is_csr
    da_out_loaded = regridder_loaded(da_in)

    np.testing.assert_allclose(da_out_loaded.values, da_out_gen.values, rtol=1e-15, atol=1e-15)


def test_regridder_categorical():
    """Verify that categorical/fractional remapping works perfectly."""
    # Source 2x2 grid
    lons_in = [10.0, 20.0]
    lats_in = [10.0, 20.0]

    # 2x2 cells with category values: 1 (forest), 2 (water), 3 (urban)
    categories = np.array([[1, 2], [1, 3]])

    ds_in = xr.Dataset(
        {
            "land_use": (["lat", "lon"], categories),
            "lat": (["lat"], lats_in),
            "lon": (["lon"], lons_in),
        }
    )

    # Coarse 1x1 destination grid spanning the entire source
    ds_out = xr.Dataset({"lat": (["lat"], [15.0]), "lon": (["lon"], [15.0])})

    regridder = axis.Regridder(ds_in, ds_out, method="nearest")

    # 1. Test auto-discovery of categories
    ds_fraction = regridder.regrid_categorical(ds_in["land_use"])
    assert "fraction_1" in ds_fraction
    assert "fraction_2" in ds_fraction
    assert "fraction_3" in ds_fraction

    # 2. Test dictionary mapping
    mapping = {1: "forest", 2: "water", 3: "urban"}
    ds_mapped = regridder.regrid_categorical(ds_in["land_use"], categories=mapping)
    assert "fraction_forest" in ds_mapped
    assert "fraction_water" in ds_mapped
    assert "fraction_urban" in ds_mapped

    # Verify exact area/centroid fractions
    for var in ds_mapped.data_vars:
        val = ds_mapped[var].values[0, 0]
        assert val == 0.0 or val == 1.0


def test_numpy_transform_preserves_float32_and_skipna(sample_grids):
    source, target = sample_grids
    regridder = axis.Regridder(source, target, method="bilinear", skipna=True)
    values = np.full((source.sizes["lat"], source.sizes["lon"]), 3, dtype=np.float32)
    values[2, 2] = np.nan
    expected = regridder(xr.DataArray(values, dims=["lat", "lon"], coords=source.coords)).values
    for array in (values, values.ravel(), values[None, ...]):
        actual = regridder.transform(array)
        assert actual.dtype == np.float32
        np.testing.assert_array_equal(actual.reshape(expected.shape), expected)
    assert np.isfinite(expected).all()


def test_single_field_numpy_integer_transform_preserves_fractional_result():
    source = xr.Dataset(coords={"lon": [0.0, 10.0, 20.0], "lat": [0.0, 10.0, 20.0]})
    target = xr.Dataset(coords={"lon": [5.0, 15.0], "lat": [5.0, 15.0]})
    values = np.tile(np.arange(3), (3, 1))
    regridder = axis.Regridder(source, target, method="bilinear")
    for array in (values, values.ravel()):
        result = regridder.transform(array)
        assert result.dtype == np.float64
        np.testing.assert_allclose(result, [[0.5, 1.5], [0.5, 1.5]])


@pytest.mark.parametrize("index_kind", ["row", "column"])
def test_weights_file_rejects_out_of_range_indices(sample_grids, tmp_path, index_kind):
    source, target = sample_grids
    regridder = axis.Regridder(source, target, method="bilinear")
    matrix = regridder._weights_matrix
    blob = bytearray(matrix.to_bytes())
    index_dtype = matrix.factor_row.dtype
    # The v1 cache stores a 40-byte header, then weights, rows, and columns.
    offset = 40 + matrix.nnz * np.dtype(np.float64).itemsize
    if index_kind == "column":
        offset += matrix.nnz * index_dtype.itemsize
    index = np.frombuffer(blob, dtype=index_dtype, count=1, offset=offset)
    index[0] = matrix.n_dst if index_kind == "row" else matrix.n_src

    path = tmp_path / "invalid-weights.bin"
    path.write_bytes(blob)
    with pytest.raises(ValueError, match=rf"COO {index_kind} index"):
        axis.Regridder(source, target, weights_file=str(path))


@pytest.mark.parametrize("grid_format", ["none", "geometry", "dict", "xarray"])
@pytest.mark.parametrize("skipna", [False, True])
def test_weights_file_reloads_numpy_input(sample_grids, tmp_path, grid_format, skipna):
    source, target = sample_grids
    reference = axis.Regridder(source, target, method="bilinear", skipna=skipna)
    path = tmp_path / "weights.bin"
    reference.to_file(str(path))

    grids = (None, None)
    if grid_format == "geometry":
        grids = tuple(axis.RectilinearGrid(grid.lon.values, grid.lat.values) for grid in (source, target))
    elif grid_format == "dict":
        grids = tuple({"lon": grid.lon.values, "lat": grid.lat.values} for grid in (source, target))
    elif grid_format == "xarray":
        grids = source, target
    loaded = axis.Regridder(*grids, weights_file=str(path), skipna=skipna)

    values = np.arange(reference._weights_matrix.n_src, dtype=np.float32)
    values[3] = np.nan
    expected = reference.transform(values)
    if grid_format != "xarray":
        expected = expected.ravel()
        assert loaded._dims_source == loaded._dims_target == ("ncol",)
        batch = loaded.transform(np.stack((values, values)))
        np.testing.assert_allclose(batch, np.stack((expected, expected)))
        labeled = loaded.transform(xr.DataArray(values, dims=("ncol",)))
        assert labeled.dims == ("ncol",)
        np.testing.assert_allclose(labeled.values, expected)
    np.testing.assert_allclose(loaded.transform(values), expected)
    assert loaded._weights_matrix.is_csr
    if skipna:
        np.testing.assert_allclose(loaded._total_weights, reference._total_weights)
    else:
        assert loaded._total_weights is None


def test_scalar_options_validate_and_accept_nearest_neighbor_alias(sample_grids):
    source, target = sample_grids
    values = np.arange(source.sizes["lat"] * source.sizes["lon"], dtype=float)
    expected = axis.Regridder(source, target, method="nearest")(values)
    result = axis.Regridder(source, target, method="nearest_neighbor", norm_type="FRACAREA", unmapped="IGNORE")(values)
    np.testing.assert_array_equal(result, expected)

    with pytest.raises(ValueError, match="norm_type"):
        axis.Regridder(source, target, norm_type="invalid")
    with pytest.raises(ValueError, match="unmapped action"):
        axis.Regridder(source, target, unmapped="invalid")


def test_geometry_shapes_use_gaussian_axes_and_multiface_cells():
    gaussian = axis.GaussianGrid(np.arange(0.0, 360.0, 90.0), np.rad2deg(np.arcsin(np.polynomial.legendre.leggauss(3)[0])))
    values = xr.DataArray(np.ones((3, 4)), dims=("lat", "lon"))
    regridder = axis.Regridder(gaussian, gaussian, method="nearest")
    result = regridder(values)
    assert result.dims == ("lat", "lon")
    np.testing.assert_array_equal(result.lat, gaussian.lats)
    np.testing.assert_array_equal(result.lon, gaussian.lons)
    with pytest.raises(ValueError, match="source grid shape"):
        regridder(np.ones((4, 3)))

    faces = [
        {"ni": 1, "nj": 1, "node_coords": np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float)},
        {"ni": 1, "nj": 1, "node_coords": np.array([[1, 0], [2, 0], [1, 1], [2, 1]], dtype=float)},
    ]
    connections = [{"face_a": 0, "edge_a": "east", "face_b": 1, "edge_b": "west", "reversed": False}]
    multiface = axis.MultiFaceGrid(faces, connections)
    regridder = axis.Regridder(multiface, multiface, method="nearest")
    np.testing.assert_array_equal(regridder(np.array([[1.0, 2.0], [3.0, 4.0]])), [[1.0, 2.0], [3.0, 4.0]])


@pytest.mark.parametrize("pre_fitted", [False, True])
def test_xarray_accessor_forward_keep_attrs(sample_grids, pre_fitted):
    source, target = sample_grids
    field = xr.DataArray(
        np.ones((source.sizes["lat"], source.sizes["lon"])), dims=("lat", "lon"), coords=source.coords, attrs={"units": "K"}
    )
    ds = field.to_dataset(name="air_temperature").assign_attrs(title="Example")
    target_arg = axis.Regridder(source, target) if pre_fitted else target
    assert field.axis.to(target_arg).attrs == field.attrs
    assert field.axis.to(target_arg, keep_attrs=False).attrs == {}
    assert ds.axis.to(target_arg).attrs == ds.attrs
    result = ds.axis.to(target_arg, keep_attrs=False)
    assert result.attrs == {}
    assert result.air_temperature.attrs == {}
    if pre_fitted:
        with pytest.raises(TypeError, match="method"):
            field.axis.to(target_arg, method="nearest")
