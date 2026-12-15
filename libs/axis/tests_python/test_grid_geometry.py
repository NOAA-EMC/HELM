# test_grid_geometry.py
#
# Verifies explicit coordinate layouts (Rectilinear, Curvilinear, Unstructured).

import numpy as np
import pytest
import xarray as xr
from axis import Regridder, axis_py
from axis.grid import (
    CurvilinearGrid,
    GaussianGrid,
    GridFactory,
    MultiFaceGrid,
    RectilinearGrid,
    ReducedGaussianGrid,
    UnstructuredMesh,
    _get_mesh_info,
    _get_ugrid_info,
    _longitude_centers_and_edges,
    create_axis_mesh,
)


def test_rectilinear_grid_generation():
    lons = np.linspace(-180, 180, 36)
    lats = np.linspace(-90, 90, 18)

    grid = RectilinearGrid(lons, lats)
    mesh = grid.to_mesh()

    # 36 * 18 cell mesh has (36+1)*(18+1) = 37 * 19 = 703 nodes, and 36 * 18 = 648 cells
    assert mesh.n_nodes == 703
    assert mesh.n_cells == 648


def test_curvilinear_grid_generation():
    # 5x5 grid centers
    x = np.arange(5)
    y = np.arange(5)
    lons, lats = np.meshgrid(x, y)

    grid = CurvilinearGrid(lons, lats)
    mesh = grid.to_mesh()

    # Curvilinear corner synthesis pads (ny, nx) cells to (ny+1, nx+1) corners
    # For a 5x5 center array: NY=5, NX=5 -> Corners: (NY+1)*(NX+1) = 36 nodes, NY*NX = 25 cells
    assert mesh.n_nodes == 36
    assert mesh.n_cells == 25


def test_curvilinear_grid_can_require_authoritative_corners():
    lons, lats = np.meshgrid(np.array([0.25, 0.75]), np.array([0.25, 0.75]))
    corner_lons, corner_lats = np.meshgrid(np.array([0.0, 0.5, 1.0]), np.array([0.0, 0.5, 1.0]))
    grid = CurvilinearGrid(
        lons,
        lats,
        corner_policy="require_explicit",
        corner_lons=corner_lons,
        corner_lats=corner_lats,
    )
    mesh = grid.to_mesh()
    assert mesh.n_cells == 4
    assert mesh.n_nodes == 9


def test_rectilinear_center_conversion_uses_native_explicit_bounds():
    grid = RectilinearGrid(np.array([45.0, 135.0, 225.0, 315.0]), np.array([-45.0, 45.0]), longitude_periodic=True)
    mesh = grid.to_mesh()
    assert mesh.n_cells == 8
    assert mesh.n_nodes == 15


def test_gaussian_grid_constructs_quadrature_bands_from_centers():
    mu, _ = np.polynomial.legendre.leggauss(4)
    lats = np.degrees(np.arcsin(mu))
    lons = np.array([45.0, 135.0, 225.0, 315.0])
    mesh = GaussianGrid(lons, lats).to_mesh()
    assert mesh.n_cells == 16
    assert mesh.n_nodes == 25


def test_reduced_gaussian_grid_preserves_ragged_cell_count():
    grid = ReducedGaussianGrid(
        np.array([-60.0, 0.0, 60.0]),
        [np.array([-180.0, -60.0, 60.0, 180.0]), np.array([-180.0, 0.0, 180.0])],
        longitude_periodic=True,
    )
    mesh = grid.to_mesh()
    assert mesh.n_cells == 5


def test_multiface_grid_welds_explicit_shared_edge():
    faces = [
        {"ni": 1, "nj": 1, "node_coords": np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float64)},
        {"ni": 1, "nj": 1, "node_coords": np.array([[1, 0], [2, 0], [1, 1], [2, 1]], dtype=np.float64)},
    ]
    connections = [{"face_a": 0, "edge_a": "east", "face_b": 1, "edge_b": "west", "reversed": False}]
    mesh = MultiFaceGrid(faces, connections).to_mesh()
    assert mesh.n_cells == 2
    assert mesh.n_nodes == 6


def test_unstructured_mesh_generation():
    # Define a single triangular cell with 3 nodes
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]], dtype=np.float64)
    offsets = np.array([0, 3], dtype=np.int64)
    indices = np.array([0, 1, 2], dtype=np.int64)

    mesh_geom = UnstructuredMesh(coords, offsets, indices)
    mesh = mesh_geom.to_mesh()

    assert mesh.n_nodes == 3
    assert mesh.n_cells == 1


def test_periodic_nonuniform_descending_longitudes_span_one_period():
    lons = np.array([320.0, 240.0, 130.0, 40.0])
    lats = np.array([-45.0, 45.0])
    ds = xr.Dataset(coords={"lon": ("x", lons), "lat": ("y", lats)})

    assert create_axis_mesh(ds, periodic=True).n_cells == 8
    assert GridFactory.from_xarray(ds, periodic=True).to_mesh().n_cells == 8
    assert GridFactory.from_dict({"lon": lons, "lat": lats}, periodic=True).to_mesh().n_cells == 8
    _, periodic_edges = _longitude_centers_and_edges(lons, True, 360.0)
    _, regional_edges = _longitude_centers_and_edges(lons, False, 360.0)
    np.testing.assert_allclose(periodic_edges, [360, 280, 185, 85, 0])
    np.testing.assert_allclose(regional_edges, [360, 280, 185, 85, -5])


@pytest.mark.parametrize("fill", [np.nan, -999])
def test_cf_ugrid_keeps_mixed_face_arity(fill):
    ds = xr.Dataset(
        data_vars={
            "topology": (
                (),
                0,
                {
                    "cf_role": "mesh_topology",
                    "node_coordinates": "node_y node_x",
                    "face_node_connectivity": "face_nodes",
                    "face_dimension": "elements",
                },
            ),
            "node_x": ("points", [0, 1, 1, 0, -1], {"standard_name": "longitude"}),
            "node_y": ("points", [0, 0, 1, 1, 1], {"standard_name": "latitude"}),
            "face_nodes": (("corners", "elements"), [[1, 1], [2, 4], [3, 5], [4, fill]], {"start_index": 1, "_FillValue": -999}),
        }
    )
    _, _, offsets, indices = _get_ugrid_info(ds)
    np.testing.assert_array_equal(offsets, [0, 4, 7])
    np.testing.assert_array_equal(indices, [0, 1, 2, 3, 0, 3, 4])
    assert _get_mesh_info(ds)[2:4] == ((2,), ("elements",))
    assert create_axis_mesh(ds).n_cells == 2
    ds["face_nodes"][2, 1] = 6
    with pytest.raises(ValueError, match="invalid node index"):
        create_axis_mesh(ds)


def test_cf_ugrid_accepts_flat_triangle_connectivity():
    ds = xr.Dataset(
        {
            "topology": (
                (),
                0,
                {
                    "cf_role": "mesh_topology",
                    "node_coordinates": "node_x node_y",
                    "face_node_connectivity": "face_nodes",
                },
            ),
            "node_x": ("points", [0, 1, 1, 0]),
            "node_y": ("points", [0, 0, 1, 1]),
            "face_nodes": ("corners", [1, 2, 3, 1, 3, 4], {"start_index": 1}),
        }
    )
    _, _, offsets, indices = _get_ugrid_info(ds)
    np.testing.assert_array_equal(offsets, [0, 3, 6])
    np.testing.assert_array_equal(indices, [0, 1, 2, 0, 2, 3])
    assert _get_mesh_info(ds)[2:4] == ((2,), ("ncol",))
    assert create_axis_mesh(ds).n_cells == 2


@pytest.mark.parametrize("tiled", [False, True])
def test_cf_cell_bounds_weld_shared_dateline_vertices(tiled):
    lon = [[179.5, -179.5]]
    lat = [[0.5, 0.5]]
    corner_lons = [[[179, 180, 180, 179, 179], [-180, -179, -179, -180, -180]]]
    corner_lats = [[[0, 0, 1, 1, 0], [0, 0, 1, 1, 0]]]
    shape = (2, 1, 1) if tiled else (1, 2)
    dims = ("tile", "row", "column") if tiled else ("row", "column")
    ds = xr.Dataset(
        {
            "latitude": (dims, np.reshape(lat, shape), {"bounds": "latitude_vertices"}),
            "longitude": (dims, np.reshape(lon, shape), {"bounds": "longitude_vertices"}),
            "latitude_vertices": (dims + ("vertices",), np.reshape(corner_lats, shape + (5,))),
            "longitude_vertices": (dims + ("vertices",), np.reshape(corner_lons, shape + (5,))),
        }
    )

    mesh = create_axis_mesh(ds)
    assert mesh.n_cells == 2
    assert mesh.n_nodes == 6


def test_cubed_sphere_supergrid_welds_tile_edge():
    x = np.stack([np.tile([179, 179.5, 180], (3, 1)), np.tile([-180, -179.5, -179], (3, 1))])
    y = np.broadcast_to(np.array([0, 0.5, 1])[None, :, None], x.shape)
    ds = xr.Dataset(
        {
            "lon": (("tile", "y_cell", "x_cell"), x[:, 1:2, 1:2]),
            "lat": (("tile", "y_cell", "x_cell"), y[:, 1:2, 1:2]),
            "x": (("tile", "y_super", "x_super"), x),
            "y": (("tile", "y_super", "x_super"), y),
        }
    )
    mesh = create_axis_mesh(ds)
    assert mesh.n_cells == 2
    assert mesh.n_nodes == 6


def test_cf_projected_axes_select_referenced_mapping_and_scale_kilometers(monkeypatch):
    ds = xr.Dataset(
        {
            "air": (("row", "column"), np.ones((2, 2)), {"grid_mapping": "geo: latitude longitude local: easting northing"}),
            "geo": ((), 0, {"grid_mapping_name": "latitude_longitude"}),
            "local": (
                (),
                0,
                {
                    "grid_mapping_name": "lambert_conformal_conic",
                    "standard_parallel": [30.0, 60.0],
                    "latitude_of_projection_origin": 40.0,
                    "longitude_of_central_meridian": -110.0,
                    "false_easting": 3.0,
                    "semi_major_axis": 6370000.0,
                },
            ),
        },
        coords={
            "latitude": (("row", "column"), np.full((2, 2), 45.0), {"standard_name": "latitude"}),
            "longitude": (("row", "column"), np.full((2, 2), 15.0), {"standard_name": "longitude"}),
            "easting": ("column", [3.0, 4.0], {"standard_name": "projection_x_coordinate", "units": "km"}),
            "northing": ("row", [1000.0, 2000.0], {"axis": "Y", "units": "m"}),
        },
    )
    assert _get_mesh_info(ds)[2:4] == ((2, 2), ("row", "column"))

    def projected_mesh(nx, ny, definition, x, y):
        assert (nx, ny) == (2, 2)
        assert {"+proj=lcc", "+lat_1=30.0", "+lat_2=60.0", "+lon_0=-110.0", "+x_0=3000.0", "+a=6370000.0"} <= set(
            definition.split()
        )
        np.testing.assert_array_equal(x, [3000.0, 4000.0, 3000.0, 4000.0])
        np.testing.assert_array_equal(y, [1000.0, 1000.0, 2000.0, 2000.0])

    monkeypatch.setattr(axis_py, "HAVE_PROJ", True)
    monkeypatch.setattr(axis_py, "make_projected_mesh", projected_mesh)
    create_axis_mesh(ds)


@pytest.mark.skipif(not axis_py.HAVE_PROJ, reason="axis_py built without PROJ")
@pytest.mark.parametrize(
    "mapping",
    [
        {"grid_mapping_name": "mercator", "longitude_of_projection_origin": 0.0, "standard_parallel": 0.0},
        {
            "grid_mapping_name": "polar_stereographic",
            "latitude_of_projection_origin": 90.0,
            "straight_vertical_longitude_from_pole": 10.0,
            "standard_parallel": 60.0,
        },
        {"grid_mapping_name": "stereographic", "latitude_of_projection_origin": 20.0},
        {"grid_mapping_name": "albers_conical_equal_area", "standard_parallel": [30.0, 60.0]},
        {"grid_mapping_name": "lambert_azimuthal_equal_area", "latitude_of_projection_origin": 20.0},
        {
            "grid_mapping_name": "geostationary",
            "longitude_of_projection_origin": 0.0,
            "perspective_point_height": 35786023.0,
            "sweep_angle_axis": "x",
        },
        {"proj_string": "+proj=merc +lon_0=0 +datum=WGS84 +units=km +type=crs"},
    ],
)
def test_cf_projected_mesh_from_coordinates_without_auxiliary_lonlat(mapping):
    ds = xr.Dataset(
        {"crs": ((), 0, mapping), "air": (("north", "east"), np.ones((2, 2)), {"grid_mapping": "crs"})},
        coords={
            "east": ("east", [1000, 2000], {"axis": "X", "units": "m"}),
            "north": ("north", [1000, 2000], {"axis": "Y", "units": "m"}),
        },
    )
    assert create_axis_mesh(ds).n_cells == 4


@pytest.mark.skipif(not axis_py.HAVE_PROJ, reason="axis_py built without PROJ")
def test_cf_projected_mesh_scales_coordinate_units_to_wkt_units():
    pyproj = pytest.importorskip("pyproj")
    crs = pyproj.CRS.from_proj4("+proj=merc +lon_0=15 +datum=WGS84 +units=km +type=crs")
    ds = xr.Dataset(
        {
            "crs": ((), 0, {"crs_wkt": crs.to_wkt()}),
            "field": (("north", "east"), [[1, 2], [3, 4]], {"grid_mapping": "crs"}),
        },
        coords={
            "east": ("east", [0, 10000], {"axis": "X", "units": "m"}),
            "north": ("north", [0, 10000], {"axis": "Y", "units": "m"}),
        },
    )
    lon, lat = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(10, 10)
    target = xr.Dataset(coords={"lon": ("lon", [lon]), "lat": ("lat", [lat])})
    output = Regridder(ds, target, method="nearest")(ds["field"])
    np.testing.assert_array_equal(output, [[4]])
