# SPDX-License-Identifier: Apache-2.0
"""Mesh construction from structured, unstructured, and named-grid geometries.

Provides the low-level Geometry classes that convert lat/lon vectors, 2-D
curvilinear arrays, Gaussian and reduced-Gaussian rows, cubed-sphere face
layouts, and CSR unstructured meshes into the engine's internal
``axis_py.Mesh``, plus the xarray auto-detection helpers used by ``Grid``.
"""

import re
from collections.abc import Hashable, Iterable, Iterator

import numpy as np
import xarray as xr

from . import axis_py

_CRS_ATTRIBUTES = ("crs_wkt", "spatial_ref", "proj4", "proj_string", "proj4text")


def _get_non_spatial_dims(ds: xr.Dataset) -> set[str]:
    """Identify and filter out non-spatial dimensions (Time, Z, Member)."""
    spatial_keywords = {
        "lat",
        "lon",
        "x",
        "y",
        "node",
        "face",
        "element",
        "cell",
        "n_pts",
        "ncol",
        "ncells",
        "grid_size",
        "vert",
        "vertex",
        "vertices",
        "tile",
    }
    non_spatial = set()
    for d in ds.dims:
        d_lower = str(d).lower()
        if not any(kw in d_lower for kw in spatial_keywords):
            non_spatial.add(str(d))
    return non_spatial


def _find_coord(ds: xr.Dataset, name: str) -> xr.DataArray | None:
    """Prefer a geographic standard name or directional degree units."""
    suffix = (
        ("degrees_north", "degree_north", "degrees_n", "degree_n")
        if name == "latitude"
        else (
            "degrees_east",
            "degree_east",
            "degrees_e",
            "degree_e",
        )
    )
    for var in ds.variables:
        coord = ds[var]
        if coord.attrs.get("standard_name") == name or str(coord.attrs.get("units", "")).lower() in suffix:
            return coord
    return None


def _grid_mappings(ds: xr.Dataset) -> Iterator[tuple[dict, Iterable[Hashable]]]:
    """Yield grid mappings and their coordinate names in CF reference order."""
    referenced = set()
    for var in ds.variables:
        mapping = ds[var].attrs.get("grid_mapping", ds[var].encoding.get("grid_mapping", ""))
        tokens = str(mapping).split()
        if len(tokens) == 1 and not tokens[0].endswith(":"):
            name = tokens[0]
            if name in ds:
                referenced.add(name)
                yield ds[name].attrs, ()
            continue
        start = 0
        while start < len(tokens):
            name = tokens[start].removesuffix(":")
            end = start + 1
            while end < len(tokens) and not tokens[end].endswith(":"):
                end += 1
            if tokens[start].endswith(":") and name in ds:
                referenced.add(name)
                yield ds[name].attrs, tokens[start + 1 : end]
            start = end

    for var in ds.variables if not referenced else ():
        attrs = ds[var].attrs
        if any(key in attrs for key in ("grid_mapping_name", *_CRS_ATTRIBUTES)):
            yield attrs, ()
    yield ds.attrs, ()


def _projected_axis(ds: xr.Dataset, names: Iterable[Hashable], axis: str) -> xr.DataArray | None:
    standard_names = {f"projection_{axis}_coordinate", f"projection_{axis}_angular_coordinate"}
    candidates = []
    for name in names:
        if name not in ds:
            continue
        var = ds[name]
        if var.ndim not in (1, 2):
            continue
        standard = var.attrs.get("standard_name")
        units = str(var.attrs.get("units", "")).lower()
        if standard in {"latitude", "longitude", "grid_latitude", "grid_longitude"} or "degree" in units:
            continue
        if standard in standard_names:
            return var
        if str(var.attrs.get("axis", "")).upper() == axis.upper() or str(name).lower() in {axis, axis + "c"}:
            candidates.append(var)
    return candidates[0] if candidates else None


def _cf_projection(attrs: dict, axis_units: tuple[float, float]) -> str | None:
    """Translate CF projected mapping parameters into a source CRS for PROJ."""
    name = attrs.get("grid_mapping_name")
    if name in {"latitude_longitude", "rotated_latitude_longitude"}:
        return None

    for key in _CRS_ATTRIBUTES:
        definition = attrs.get(key)
        if isinstance(definition, str) and definition.strip():
            definition = definition.strip()
            if definition.upper().startswith(("GEOGCS[", "GEOGCRS[", "GEOGRAPHICCRS[", "GEODCRS[")) or re.search(
                r"\+proj=(?:longlat|latlong|lonlat|latlon)(?:\s|$)", definition
            ):
                return None
            return definition

    names = {
        "lambert_conformal_conic": "lcc",
        "stereographic": "stere",
        "polar_stereographic": "stere",
        "mercator": "merc",
        "albers_conical_equal_area": "aea",
        "lambert_azimuthal_equal_area": "laea",
        "geostationary": "geos",
        "transverse_mercator": "tmerc",
    }
    if name not in names:
        return None

    params: dict[str, str | float] = {"proj": names[name], "units": "m", "type": "crs"}
    origins = {
        "latitude_of_projection_origin": "lat_0",
        "longitude_of_projection_origin": "lon_0",
        "longitude_of_central_meridian": "lon_0",
        "straight_vertical_longitude_from_pole": "lon_0",
        "scale_factor_at_projection_origin": "k_0",
        "scale_factor_at_central_meridian": "k_0",
        "perspective_point_height": "h",
        "longitude_of_prime_meridian": "pm",
    }
    for cf_name, proj_name in origins.items():
        if cf_name in attrs:
            params[proj_name] = float(attrs[cf_name])
    if "false_easting" in attrs:
        params["x_0"] = float(attrs["false_easting"]) * axis_units[0]
    if "false_northing" in attrs:
        params["y_0"] = float(attrs["false_northing"]) * axis_units[1]

    if "standard_parallel" in attrs:
        parallels = np.atleast_1d(attrs["standard_parallel"])
        if name in {"lambert_conformal_conic", "albers_conical_equal_area"}:
            params["lat_1"] = float(parallels[0])
            params["lat_2"] = float(parallels[-1])
        elif name in {"mercator", "polar_stereographic", "stereographic"}:
            params["lat_ts"] = float(parallels[0])

    if name == "geostationary":
        sweep = attrs.get("sweep_angle_axis")
        if sweep is None:
            sweep = {"x": "y", "y": "x"}.get(attrs.get("fixed_angle_axis", ""), "y")
        if sweep not in {"x", "y"}:
            raise ValueError("geostationary sweep_angle_axis must be x or y")
        params["sweep"] = sweep

    if "earth_radius" in attrs:
        params["R"] = float(attrs["earth_radius"])
    elif "semi_major_axis" in attrs:
        params["a"] = float(attrs["semi_major_axis"])
        if "semi_minor_axis" in attrs:
            params["b"] = float(attrs["semi_minor_axis"])
        elif attrs.get("inverse_flattening", 0):
            params["rf"] = float(attrs["inverse_flattening"])
        else:
            params["b"] = params["a"]
    else:
        params["datum"] = "WGS84"

    return " ".join(f"+{key}={value}" for key, value in params.items())


def _find_projected_grid(ds: xr.Dataset) -> tuple[xr.DataArray, xr.DataArray, str, dict] | None:
    for attrs, names in _grid_mappings(ds):
        candidates = names or ds.variables
        x = _projected_axis(ds, candidates, "x")
        y = _projected_axis(ds, candidates, "y")
        if x is None or y is None:
            continue
        unit_scales = tuple(_axis_meters_per_unit(coord, attrs) for coord in (x, y))
        definition = _cf_projection(attrs, (unit_scales[0], unit_scales[1]))
        if definition is None:
            continue
        if x.ndim == y.ndim == 1 and x.dims != y.dims:
            return x, y, definition, attrs
        if x.ndim == y.ndim == 2 and set(x.dims) == set(y.dims):
            return x, y.transpose(*x.dims), definition, attrs
    return None


_METERS_PER_UNIT = {
    "m": 1.0,
    "meter": 1.0,
    "metre": 1.0,
    "meters": 1.0,
    "metres": 1.0,
    "km": 1000.0,
    "kilometer": 1000.0,
    "kilometre": 1000.0,
    "kilometers": 1000.0,
    "kilometres": 1000.0,
    "ft": 0.3048,
    "us-ft": 1200.0 / 3937.0,
}


def _axis_meters_per_unit(coord: xr.DataArray, attrs: dict) -> float:
    units = str(coord.attrs.get("units", "")).strip().lower()
    if units in {"rad", "radian", "radians", "microradian", "microradians", "urad"} and "perspective_point_height" in attrs:
        height = float(attrs["perspective_point_height"])
        return height * (1e-6 if units in {"microradian", "microradians", "urad"} else 1.0)
    return _METERS_PER_UNIT.get(units, 1.0)


def _projected_unit_scale(coord: xr.DataArray, definition: str, attrs: dict) -> float:
    units = str(coord.attrs.get("units", "")).strip().lower()
    if not units:
        return 1.0
    if units in {"rad", "radian", "radians", "microradian", "microradians", "urad"}:
        if "perspective_point_height" not in attrs and "+proj=geos" in definition:
            match = re.search(r"\+h=([^\s]+)", definition)
            if match:
                attrs = {"perspective_point_height": float(match[1])}
        if "perspective_point_height" not in attrs:
            raise ValueError(f"angular projected coordinate {coord.name!r} requires perspective_point_height")
    elif units not in _METERS_PER_UNIT:
        raise ValueError(f"unsupported projected units {units!r} on coordinate {coord.name!r}")
    crs_units = re.search(r"\+units=([^\s]+)", definition)
    to_meter = re.search(r"\+to_meter=([^\s]+)", definition)
    wkt_units = re.findall(r'(?:LENGTHUNIT|\bUNIT)\s*\[\s*"[^"]+"\s*,\s*([\d.eE+-]+)', definition, re.IGNORECASE)
    if to_meter:
        crs_scale = float(to_meter[1])
    elif crs_units:
        crs_scale = _METERS_PER_UNIT[crs_units[1]]
    else:
        crs_scale = float(wkt_units[-1]) if wkt_units else 1.0
    return _axis_meters_per_unit(coord, attrs) / crs_scale


def _ugrid_variables(ds: xr.Dataset) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray, str] | None:
    for var in ds.variables:
        attrs = ds[var].attrs
        if attrs.get("cf_role") != "mesh_topology":
            continue
        coords = attrs.get("node_coordinates", "").split()
        if len(coords) != 2 or any(coord not in ds for coord in coords):
            raise ValueError(f"UGRID topology {var!r} requires two node_coordinates")
        lon, lat = (ds[coord] for coord in coords)
        if (
            lon.attrs.get("standard_name") == "latitude"
            or str(lon.attrs.get("units", "")).endswith(("_north", "_N", "_n"))
            or (lat.attrs.get("standard_name") == "longitude")
        ):
            lon, lat = lat, lon
        conn_name = attrs.get("face_node_connectivity")
        if conn_name not in ds:
            raise ValueError(f"UGRID topology {var!r} requires face_node_connectivity")
        connectivity = ds[conn_name]
        if connectivity.ndim == 1:
            if connectivity.size % 3:
                raise ValueError("Flat UGRID triangle connectivity length must be divisible by three")
            face_dim = attrs.get("face_dimension", "ncol")
            faces = connectivity.size // 3
            if face_dim in ds.sizes and ds.sizes[face_dim] != faces:
                raise ValueError("UGRID face_dimension does not match the number of triangles")
            triangles = xr.DataArray(
                connectivity.data.reshape(faces, 3),
                dims=(face_dim, "_axis_triangle_vertex"),
                attrs=connectivity.attrs,
            )
            triangles.encoding = connectivity.encoding
            return lon, lat, triangles, face_dim
        if connectivity.ndim != 2:
            raise ValueError("UGRID face_node_connectivity must be flat triangles or a two-dimensional face array")
        face_dim = attrs.get("face_dimension", connectivity.dims[0])
        if face_dim not in connectivity.dims:
            raise ValueError("UGRID face_dimension must index face_node_connectivity")
        return lon, lat, connectivity.transpose(face_dim, ...), face_dim
    return None


def _get_mesh_info(
    ds: xr.Dataset | xr.DataArray,
    method: str | None = None,
) -> tuple[xr.DataArray, xr.DataArray, tuple[int, ...], tuple[str, ...], bool]:
    """Detect grid type and extract coordinate DataArrays and dimensions."""
    if isinstance(ds, xr.DataArray):
        ds = ds.to_dataset(name="_axis_data")
    ugrid = _ugrid_variables(ds)
    if ugrid is not None:
        node_lon, node_lat, connectivity, face_dim = ugrid
        return node_lon, node_lat, (connectivity.sizes[face_dim],), (face_dim,), True

    projected = _find_projected_grid(ds)
    if projected is not None:
        x, y, _, _ = projected
        if x.ndim == 1:
            return x, y, (y.size, x.size), (str(y.dims[0]), str(x.dims[0])), False
        return x, y, x.shape, tuple(map(str, x.dims)), False

    lat = _find_coord(ds, "latitude")
    if lat is None:
        lat = next((ds[v] for v in ("lat", "latCell", "lat_face", "lat_node", "latitude", "grid_center_lat") if v in ds), None)
    if lat is None:
        raise KeyError("Could not find latitude coordinates in dataset.")

    lon_name = str(lat.name).replace("lat", "lon").replace("LAT", "LON")
    lon = ds[lon_name] if lon_name in ds else _find_coord(ds, "longitude")
    if lon is None:
        lon = next((ds[v] for v in ("lon", "lonCell", "lon_face", "lon_node", "longitude", "grid_center_lon") if v in ds), None)
    if lon is None:
        raise KeyError("Could not find matching longitude coordinates.")

    # Retain arbitrary horizontal dimension names, including tile and face axes.
    non_spatial_names = {"time", "times", "member", "ensemble", "realization", "level", "lev", "depth", "height", "pressure"}
    non_spatial_dims = {
        dim
        for dim in (*lat.dims, *lon.dims)
        if str(dim).lower() in non_spatial_names or (dim in ds.coords and ds[dim].attrs.get("axis") in {"T", "Z"})
    }
    lat_isel = dict.fromkeys(non_spatial_dims.intersection(lat.dims), 0)
    lon_isel = dict.fromkeys(non_spatial_dims.intersection(lon.dims), 0)
    lat = lat.isel(lat_isel, drop=True)
    lon = lon.isel(lon_isel, drop=True)

    if lat.ndim == lon.ndim == 1 and lat.dims != lon.dims:
        return lon, lat, (lat.size, lon.size), (str(lat.dims[0]), str(lon.dims[0])), False
    if set(lat.dims) == set(lon.dims):
        lon = lon.transpose(*lat.dims)
    return lon, lat, lat.shape, tuple(map(str, lat.dims)), True


def _geographic_values(coord: xr.DataArray, units: str = "") -> np.ndarray:
    values = np.asarray(coord.values, dtype=np.float64)
    return np.degrees(values) if str(coord.attrs.get("units", units)).lower() in {"radian", "radians", "rad"} else values


def _mesh_from_cell_bounds(lat: np.ndarray, lon: np.ndarray, mask: np.ndarray | None = None) -> axis_py.Mesh:
    res = axis_py.parse_scrip_bounds(lat, lon)
    node_lon = res["node_lon"]
    if np.any(lon < 0.0) and not np.any(lon > 180.0):
        node_lon = (node_lon + 180.0) % 360.0 - 180.0
    coords = np.asfortranarray(np.column_stack([node_lon, res["node_lat"]]))
    return axis_py.make_ugrid_mesh(coords, res["conn_offsets"], res["conn_indices"], mask)


def _bounds_var(ds: xr.Dataset, coord: xr.DataArray, candidates: tuple[str, ...]) -> xr.DataArray | None:
    names = (coord.attrs.get("bounds"), coord.encoding.get("bounds"), *candidates)
    for name in names:
        if name in ds:
            bounds = ds[name]
            selected_dims = set(ds[coord.name].dims) - set(coord.dims)
            bounds = bounds.isel(dict.fromkeys(selected_dims.intersection(bounds.dims), 0), drop=True)
            corner_dims = [dim for dim in bounds.dims if dim not in coord.dims]
            if len(corner_dims) == 1 and set(coord.dims) <= set(bounds.dims):
                return bounds.transpose(*coord.dims, corner_dims[0])
    return None


def _try_cell_bounds_mesh(ds: xr.Dataset, lat: xr.DataArray, lon: xr.DataArray) -> axis_py.Mesh | None:
    lb = _bounds_var(ds, lat, ("lat_bnds", "grid_corner_lat"))
    ob = _bounds_var(ds, lon, ("lon_bnds", "grid_corner_lon"))
    if lb is None or ob is None:
        return None
    if lb.shape != ob.shape or lb.shape[:-1] != lat.shape or lat.shape != lon.shape or lb.shape[-1] < 3:
        raise ValueError("latitude and longitude bounds must supply matching polygon corners for each cell")
    mask = None
    if "grid_imask" in ds and set(ds["grid_imask"].dims) == set(lat.dims):
        mask = np.asarray(ds["grid_imask"].transpose(*lat.dims).values, dtype=np.int32).ravel()
    lat_values = _geographic_values(lb, lat.attrs.get("units", "")).reshape(-1, lb.shape[-1])
    lon_values = _geographic_values(ob, lon.attrs.get("units", "")).reshape(-1, ob.shape[-1])
    return _mesh_from_cell_bounds(lat_values, lon_values, mask)


def _synthesize_curvilinear_corners(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize (ny+1, nx+1) corner coordinates from (ny, nx) cell centers via fast 2D slicing."""
    lon = np.degrees(np.unwrap(np.unwrap(np.radians(lon), axis=1), axis=0))
    pad_lon = np.pad(lon, 1, mode="edge")
    pad_lat = np.pad(lat, 1, mode="edge")

    # Sum the 4 surrounding padded elements
    sum_lon = pad_lon[:-1, :-1] + pad_lon[:-1, 1:] + pad_lon[1:, :-1] + pad_lon[1:, 1:]
    sum_lat = pad_lat[:-1, :-1] + pad_lat[:-1, 1:] + pad_lat[1:, :-1] + pad_lat[1:, 1:]

    clon = sum_lon / 4.0
    clat = sum_lat / 4.0
    return clon, clat


def _rectilinear_cell_edges(centers: np.ndarray, clamp: tuple[float, float] | None = None) -> np.ndarray:
    """CF cell edges from a 1-D array of cell centers.

    Interior edges are midpoints of adjacent centers; the outer edges extend
    half a cell beyond the first/last center. When ``clamp`` is given (e.g.
    latitude to [-90, 90]) edges are clipped into it, so a pole-inclusive
    center vector (linspace(-90, 90, n)) yields pole-anchored cells instead
    of overflowing past the pole (where sin() turns around and the spherical
    cell area would go negative).
    """
    c = np.asarray(centers, dtype=np.float64)
    if c.ndim != 1 or not c.size:
        raise ValueError("cell centers must be a non-empty one-dimensional array")
    n = c.size
    if n == 1:
        lo, hi = c[0] - 0.5, c[0] + 0.5
        if clamp is not None:
            lo, hi = max(clamp[0], lo), min(clamp[1], hi)
        return np.array([lo, hi], dtype=np.float64)
    edges = np.empty(n + 1, dtype=np.float64)
    edges[1:-1] = 0.5 * (c[:-1] + c[1:])
    edges[0] = c[0] - 0.5 * (c[1] - c[0])
    edges[-1] = c[-1] + 0.5 * (c[-1] - c[-2])
    if clamp is not None:
        edges = np.clip(edges, clamp[0], clamp[1])
    return edges


def _longitude_direction(lons: np.ndarray, period: float) -> bool:
    """Infer the orientation of a longitude axis across coordinate wrapping."""
    steps = np.diff(lons, axis=-1)
    steps = np.where(steps > period / 2, steps - period, steps)
    steps = np.where(steps < -period / 2, steps + period, steps)
    return steps.size == 0 or bool(np.median(steps) >= 0.0)


def _longitude_centers_and_edges(lons: np.ndarray, periodic: bool, period: float) -> tuple[np.ndarray, np.ndarray]:
    lons = np.asarray(lons, dtype=np.float64)
    if lons.ndim != 1 or not lons.size:
        raise ValueError("longitude centers must be a non-empty one-dimensional array")
    if not np.isfinite(period) or period <= 0:
        raise ValueError("longitude period must be finite and positive")
    lons = np.unwrap(lons, period=period)
    edges = _rectilinear_cell_edges(lons)
    if periodic:
        oriented_period = period if lons[-1] >= lons[0] else -period
        edges[0] = (lons[0] + lons[-1] - oriented_period) / 2
        edges[-1] = edges[0] + oriented_period
    return lons, edges


def _make_regular_mesh_from_centers(
    lons: np.ndarray,
    lats: np.ndarray,
    *,
    periodic: bool = False,
    longitude_period: float = 360.0,
) -> axis_py.Mesh:
    """Build a rectilinear mesh using midpoint and oriented seam edges."""
    lons, lon_edges = _longitude_centers_and_edges(lons, periodic, longitude_period)
    lat_edges = _rectilinear_cell_edges(lats, clamp=(-90.0, 90.0))
    return _structured_mesh_from_centers(
        lons,
        lats,
        policy=axis_py.CornerPolicy.RectilinearMidpoint,
        longitude_periodic=periodic,
        longitude_period=longitude_period,
        rectilinear_bounds=(lon_edges, lat_edges),
    )


def _structured_mesh_from_centers(
    lons: np.ndarray,
    lats: np.ndarray,
    *,
    policy: axis_py.CornerPolicy,
    longitude_periodic: bool = False,
    longitude_period: float = 360.0,
    rectilinear_bounds: tuple[np.ndarray, np.ndarray] | None = None,
    gaussian_weights: np.ndarray | None = None,
) -> "axis_py.Mesh":
    """Use the C++ structured-grid corner and geometry policies for center data."""
    lon_values = np.asarray(lons, dtype=np.float64)
    lat_values = np.asarray(lats, dtype=np.float64)
    if lon_values.ndim == 1 and lat_values.ndim == 1:
        lon_grid, lat_grid = np.meshgrid(lon_values, lat_values, indexing="xy")
    elif lon_values.ndim == 2 and lat_values.shape == lon_values.shape:
        lon_grid, lat_grid = lon_values, lat_values
    else:
        raise ValueError("center coordinates must be matching 2-D arrays or 1-D rectilinear axes")
    ny, nx = lon_grid.shape
    grid = axis_py.StructuredGrid(nx, ny, lon_grid.ravel(), lat_grid.ravel(), axis_py.CoordinateSystem.SphericalDeg)
    seam = axis_py.LongitudePeriodicity(
        longitude_periodic,
        longitude_period,
        _longitude_direction(lon_values, longitude_period),
    )
    if rectilinear_bounds is not None:
        grid.set_rectilinear_bounds(rectilinear_bounds[0], rectilinear_bounds[1])
    if gaussian_weights is not None:
        grid.set_gaussian_latitude_weights(gaussian_weights)
    return grid.to_unstructured(policy, seam)


def _triangulate_mpas_mesh(ds: xr.Dataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Triangulate arbitrary polygon cells (like MPAS Voronoi cells) into triangles."""
    non_spatial_dims = _get_non_spatial_dims(ds)

    v_lat = ds["latVertex"]
    v_lon = ds["lonVertex"]
    v_conn = ds["verticesOnCell"]

    # Filter non-spatial dimensions individually to prevent mismatched dimension indexing
    isel_lat = {d: 0 for d in non_spatial_dims if d in v_lat.dims}
    if isel_lat:
        v_lat = v_lat.isel(isel_lat, drop=True)

    isel_lon = {d: 0 for d in non_spatial_dims if d in v_lon.dims}
    if isel_lon:
        v_lon = v_lon.isel(isel_lon, drop=True)

    isel_conn = {d: 0 for d in non_spatial_dims if d in v_conn.dims}
    if isel_conn:
        v_conn = v_conn.isel(isel_conn, drop=True)

    # Normalize longitudes and latitudes to degrees
    node_lat = v_lat.values
    node_lon = v_lon.values
    if np.any(np.abs(node_lat) > 2.0 * np.pi):
        pass  # Already degrees
    else:
        node_lat = np.degrees(node_lat)
        node_lon = np.degrees(node_lon)

    # Wrap longitudes to [0, 360]
    node_lon = np.mod(node_lon, 360.0)

    conn_raw = v_conn.values
    n_edges = ds["nEdgesOnCell"].values if "nEdgesOnCell" in ds else np.full(conn_raw.shape[0], conn_raw.shape[1])

    n_cells, max_edges = conn_raw.shape
    max_tris = max_edges - 2
    j = np.arange(1, max_tris + 1)
    mask = j[None, :] < (n_edges[:, None] - 1)

    v0 = np.repeat(conn_raw[:, 0:1], max_tris, axis=1) - 1
    v1 = conn_raw[:, 1:-1] - 1
    v2 = conn_raw[:, 2:] - 1

    element_conn = np.stack([v0[mask], v1[mask], v2[mask]], axis=1).flatten()
    return node_lon, node_lat, element_conn.astype(np.int64)


def _get_ugrid_info(ds: xr.Dataset) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract geographic nodes and variable-arity face connectivity as CSR."""
    variables = _ugrid_variables(ds)
    if variables is None:
        raise KeyError("Could not find CF UGRID mesh_topology variable.")
    lon, lat, face_conn, _ = variables
    if lon.ndim != 1 or lon.dims != lat.dims:
        raise ValueError("UGRID node longitude and latitude must share one dimension")
    raw = np.asarray(face_conn.values)
    valid = ~np.isnan(raw)
    for metadata in (face_conn.attrs, face_conn.encoding):
        for key in ("_FillValue", "missing_value"):
            if key in metadata and metadata[key] is not None:
                valid &= ~np.isin(raw, np.atleast_1d(metadata[key]))
    start = face_conn.attrs.get("start_index", 0)
    if start not in (0, 1):
        raise ValueError("UGRID start_index must be 0 or 1")
    indices = raw[valid]
    if np.any(indices < start) or np.any(indices >= lon.size + start) or np.any(indices != np.trunc(indices)):
        raise ValueError("UGRID face_node_connectivity has an invalid node index")
    arity = np.count_nonzero(valid, axis=1)
    if np.any(arity < 3):
        raise ValueError("UGRID faces require at least three valid nodes")
    offsets = np.zeros(face_conn.shape[0] + 1, dtype=np.int64)
    np.cumsum(arity, out=offsets[1:])
    return _geographic_values(lon), _geographic_values(lat), offsets, indices.astype(np.int64) - start


def _tile_bounds(ds: xr.Dataset, lat: xr.DataArray, lon: xr.DataArray) -> axis_py.Mesh:
    ntiles, ny, nx = lat.shape
    x = ds.get("x")
    y = ds.get("y")
    x_values = y_values = None
    if x is not None and y is not None and x.shape == y.shape:
        x_values, y_values = _geographic_values(x), _geographic_values(y)
    lon_values, lat_values = _geographic_values(lon), _geographic_values(lat)

    def cell_corners(values):
        return np.stack([values[:-1, :-1], values[:-1, 1:], values[1:, 1:], values[1:, :-1]], axis=-1).reshape(-1, 4)

    tile_lons, tile_lats = [], []
    for tile in range(ntiles):
        if x_values is None or y_values is None:
            clon, clat = _synthesize_curvilinear_corners(lon_values[tile], lat_values[tile])
        elif x_values.shape == (ntiles, 2 * ny + 1, 2 * nx + 1):
            clon, clat = x_values[tile, ::2, ::2], y_values[tile, ::2, ::2]
        elif x_values.shape == (ntiles, ny + 1, nx + 1):
            clon, clat = x_values[tile], y_values[tile]
        elif x_values.shape == (2 * ny + 1, 2 * nx + 1):
            clon, clat = x_values[::2, ::2], y_values[::2, ::2]
        else:
            clon, clat = _synthesize_curvilinear_corners(lon_values[tile], lat_values[tile])
        tile_lons.append(cell_corners(clon))
        tile_lats.append(cell_corners(clat))
    return _mesh_from_cell_bounds(np.concatenate(tile_lats), np.concatenate(tile_lons))


def create_axis_mesh(
    ds: xr.Dataset, method: str | None = None, *, periodic: bool = False, longitude_period: float = 360.0
) -> axis_py.Mesh:
    """Adapt xarray/CF metadata to the native C++ mesh constructors."""
    if _ugrid_variables(ds) is not None:
        node_lon, node_lat, offsets, indices = _get_ugrid_info(ds)
        return axis_py.make_ugrid_mesh(np.asfortranarray(np.column_stack([node_lon, node_lat])), offsets, indices)

    projected = _find_projected_grid(ds)
    if projected is not None:
        x, y, definition, attrs = projected
        if not getattr(axis_py, "HAVE_PROJ", False):
            raise RuntimeError(
                "This dataset uses projected coordinates, but axis_py was built without PROJ. "
                "Rebuild AXIS with -DAXIS_ENABLE_PROJ=ON to regrid projected grids."
            )
        xx = np.asarray(x, dtype=np.float64) * _projected_unit_scale(x, definition, attrs)
        yy = np.asarray(y, dtype=np.float64) * _projected_unit_scale(y, definition, attrs)
        if x.ndim == 1:
            xx, yy = np.meshgrid(xx, yy, indexing="xy")
        ny, nx = xx.shape
        return axis_py.make_projected_mesh(nx, ny, definition, xx.ravel(), yy.ravel())

    lon, lat, _, _, is_unstructured = _get_mesh_info(ds, method)

    if is_unstructured and "verticesOnCell" in ds and "latVertex" in ds:
        # Check if method is cell-centered (nearest/conservative/conservative2nd)
        cell_centered = (method is not None) and (method.lower() in ["nearest", "conservative", "conservative2nd"])

        # Normalize and wrap coordinates
        v_lat = ds["latVertex"]
        v_lon = ds["lonVertex"]
        non_spatial_dims = _get_non_spatial_dims(ds)
        isel_lat = {d: 0 for d in non_spatial_dims if d in v_lat.dims}
        if isel_lat:
            v_lat = v_lat.isel(isel_lat, drop=True)
        isel_lon = {d: 0 for d in non_spatial_dims if d in v_lon.dims}
        if isel_lon:
            v_lon = v_lon.isel(isel_lon, drop=True)

        node_lat = v_lat.values
        node_lon = v_lon.values
        if not np.any(np.abs(node_lat) > 2.0 * np.pi):
            node_lat = np.degrees(node_lat)
            node_lon = np.degrees(node_lon)
        node_lon = np.mod(node_lon, 360.0)
        node_coords = np.asfortranarray(np.column_stack([node_lon, node_lat]))

        if cell_centered:
            # Raw polygonal MPAS mesh directly (no triangulation!)
            v_conn = ds["verticesOnCell"]
            isel_conn = {d: 0 for d in non_spatial_dims if d in v_conn.dims}
            if isel_conn:
                v_conn = v_conn.isel(isel_conn, drop=True)

            conn_raw = v_conn.values
            n_edges = ds["nEdgesOnCell"].values if "nEdgesOnCell" in ds else np.full(conn_raw.shape[0], conn_raw.shape[1])

            n_cells, max_edges = conn_raw.shape
            mpas_conn_offsets = np.zeros(n_cells + 1, dtype=np.int64)
            mpas_conn_index_list: list[int] = []
            cell_mask = np.ones(n_cells, dtype=np.int32)
            for cell, raw_arity in enumerate(n_edges):
                arity = int(raw_arity)
                if arity < 0 or arity > max_edges:
                    raise ValueError(f"MPAS cell {cell} has invalid nEdgesOnCell={arity}")
                if arity < 3:
                    # Keep source-field indexing stable while marking
                    # inactive/empty cells explicitly. The repeated-node
                    # placeholder is never used by remapping because its
                    # mask is zero.
                    if node_coords.shape[0] == 0:
                        raise ValueError("cannot represent masked MPAS cells without any mesh vertices")
                    mpas_conn_index_list.extend([0, 0, 0])
                    cell_mask[cell] = 0
                else:
                    mpas_conn_index_list.extend((conn_raw[cell, :arity] - 1).astype(np.int64).tolist())
                mpas_conn_offsets[cell + 1] = len(mpas_conn_index_list)

            mpas_conn_indices = np.asarray(mpas_conn_index_list, dtype=np.int64)
            return axis_py.make_ugrid_mesh(node_coords, mpas_conn_offsets, mpas_conn_indices, cell_mask)
        else:
            # Triangulated MPAS (for bilinear/bicubic/patch) - C++ accelerated
            v_conn = ds["verticesOnCell"]
            isel_conn = {d: 0 for d in non_spatial_dims if d in v_conn.dims}
            if isel_conn:
                v_conn = v_conn.isel(isel_conn, drop=True)

            conn_raw = v_conn.values.astype(np.int64)
            n_edges = (
                ds["nEdgesOnCell"].values.astype(np.int64)
                if "nEdgesOnCell" in ds
                else np.full(conn_raw.shape[0], conn_raw.shape[1], dtype=np.int64)
            )

            tri_res = axis_py.triangulate_poly_cells(node_coords, conn_raw, n_edges)
            tri_conn_offsets = tri_res["conn_offsets"]
            tri_conn_indices = tri_res["conn_indices"]
            return axis_py.make_ugrid_mesh(node_coords, tri_conn_offsets, tri_conn_indices)
    lon_values, lat_values = _geographic_values(lon), _geographic_values(lat)
    if not is_unstructured:
        return _make_regular_mesh_from_centers(
            lon_values,
            lat_values,
            periodic=periodic,
            longitude_period=longitude_period,
        )

    bounds_mesh = _try_cell_bounds_mesh(ds, lat, lon)
    if bounds_mesh is not None:
        return bounds_mesh
    if lon.ndim == 2 and lat.ndim == 2:
        return _structured_mesh_from_centers(
            lon_values,
            lat_values,
            policy=axis_py.CornerPolicy.CurvilinearApproximate,
            longitude_periodic=periodic,
            longitude_period=longitude_period,
        )
    if lon.ndim == 3 and lat.shape == lon.shape:
        return _tile_bounds(ds, lat, lon)
    raise ValueError("unstructured coordinates require CF UGRID, MPAS, or cell polygon bounds")


# ==============================================================================
# Low-Level Explicit Geometry API
# ==============================================================================


class Geometry:
    """Base abstract class representing any physical coordinate layout in AXIS."""

    def to_mesh(self) -> axis_py.Mesh:
        """Convert this geometry to a unified C++ UnstructuredMesh."""
        raise NotImplementedError()


class XarrayGeometry(Geometry):
    """Wraps an xarray Dataset or DataArray to defer mesh construction."""

    def __init__(
        self,
        ds: xr.Dataset | xr.DataArray,
        method: str | None = None,
        *,
        periodic: bool = False,
        longitude_period: float = 360.0,
    ):
        """Store a labeled dataset and its mesh construction options."""
        self.ds = ds
        self.method = method
        self.periodic = periodic
        self.longitude_period = longitude_period

    def to_mesh(self) -> axis_py.Mesh:
        """Build the mesh via xarray coordinate auto-detection."""
        ds_normalized = self.ds.to_dataset(name="_axis_data") if isinstance(self.ds, xr.DataArray) else self.ds
        return create_axis_mesh(ds_normalized, self.method, periodic=self.periodic, longitude_period=self.longitude_period)


class RectilinearGrid(Geometry):
    """
    Represent a standard 2D lat-lon grid with 1-D coordinate vectors.
    """

    def __init__(self, lons: np.ndarray, lats: np.ndarray, *, longitude_periodic: bool = False, longitude_period: float = 360.0):
        """Store 1-D cell-center coordinates and longitude periodicity options."""
        self.lons = np.asarray(lons, dtype=np.float64)
        self.lats = np.asarray(lats, dtype=np.float64)
        self.longitude_periodic = bool(longitude_periodic)
        self.longitude_period = float(longitude_period)

    def to_mesh(self) -> axis_py.Mesh:
        """Convert centers to a rectilinear mesh using midpoint cell edges."""
        return _make_regular_mesh_from_centers(
            self.lons,
            self.lats,
            periodic=self.longitude_periodic,
            longitude_period=self.longitude_period,
        )


class GaussianGrid(Geometry):
    """Regular longitude grid on Gaussian latitudes, with exact quadrature bands.

    ``lats`` must be the Gaussian--Legendre nodes expressed as latitude angles,
    in either ascending or descending order. If weights are omitted, AXIS
    derives them from those nodes and rejects non-Gaussian latitude centers.
    """

    def __init__(
        self,
        lons: np.ndarray,
        lats: np.ndarray,
        latitude_weights: np.ndarray | None = None,
        *,
        longitude_periodic: bool = True,
        longitude_period: float = 360.0,
    ):
        """Store center vectors and optional authoritative quadrature weights."""
        self.lons = np.asarray(lons, dtype=np.float64)
        self.lats = np.asarray(lats, dtype=np.float64)
        self.latitude_weights = None if latitude_weights is None else np.asarray(latitude_weights, dtype=np.float64)
        self.longitude_periodic = bool(longitude_periodic)
        self.longitude_period = float(longitude_period)

    def to_mesh(self) -> axis_py.Mesh:
        """Accumulate latitude weights into exact quadrature band boundaries.

        Weights are derived from the nodes when not supplied; non-Gaussian
        centers without weights raise ValueError.
        """
        if self.lons.ndim != 1 or self.lats.ndim != 1 or self.lats.size == 0:
            raise ValueError("GaussianGrid requires non-empty one-dimensional longitude and latitude centers")
        if self.latitude_weights is None:
            mu, weights_ascending = np.polynomial.legendre.leggauss(self.lats.size)
            gaussian_lats_ascending = np.degrees(np.arcsin(mu))
            if np.allclose(self.lats, gaussian_lats_ascending, rtol=0.0, atol=1e-8):
                weights = weights_ascending
            elif np.allclose(self.lats, gaussian_lats_ascending[::-1], rtol=0.0, atol=1e-8):
                weights = weights_ascending[::-1]
            else:
                raise ValueError("latitude centers are not Gaussian-Legendre nodes; provide authoritative latitude_weights")
        else:
            weights = self.latitude_weights
            if weights.shape != self.lats.shape:
                raise ValueError("latitude_weights must have one entry per latitude row")
        if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0) or not np.isclose(np.sum(weights), 2.0, rtol=0.0, atol=1e-10):
            raise ValueError("latitude_weights must be finite, positive, and sum to 2")

        # The C++ Gaussian policy accumulates authoritative weights into exact
        # latitude boundaries. Longitude edges are midpoint/extrapolated from
        # the center vector and may span an explicitly periodic seam.
        lat_bounds = np.empty(self.lats.size + 1, dtype=np.float64)
        if self.lats.size == 1 or self.lats[0] > self.lats[-1]:
            lat_bounds[0] = 90.0
            lat_bounds[1:] = np.degrees(np.arcsin(np.clip(1.0 - np.cumsum(weights), -1.0, 1.0)))
        else:
            lat_bounds[0] = -90.0
            lat_bounds[1:] = np.degrees(np.arcsin(np.clip(-1.0 + np.cumsum(weights), -1.0, 1.0)))
        lons, lon_bounds = _longitude_centers_and_edges(self.lons, self.longitude_periodic, self.longitude_period)
        return _structured_mesh_from_centers(
            lons,
            self.lats,
            policy=axis_py.CornerPolicy.GaussianLatLon,
            longitude_periodic=self.longitude_periodic,
            longitude_period=self.longitude_period,
            rectilinear_bounds=(lon_bounds, lat_bounds),
        )


class CurvilinearGrid(Geometry):
    """
    Represent a 2D curvilinear grid with 2-D coordinate matrices.
    """

    def __init__(
        self,
        lons: np.ndarray,
        lats: np.ndarray,
        proj_string: str | None = None,
        *,
        corner_policy: str = "curvilinear_approximate",
        longitude_periodic: bool = False,
        longitude_period: float = 360.0,
        corner_lons: np.ndarray | None = None,
        corner_lats: np.ndarray | None = None,
    ):
        """Store 2-D center arrays plus projection, corner, and periodicity options."""
        self.lons = np.asarray(lons, dtype=np.float64)
        self.lats = np.asarray(lats, dtype=np.float64)
        self.proj_string = proj_string
        self.corner_policy = corner_policy
        self.longitude_periodic = bool(longitude_periodic)
        self.longitude_period = float(longitude_period)
        self.corner_lons = None if corner_lons is None else np.asarray(corner_lons, dtype=np.float64)
        self.corner_lats = None if corner_lats is None else np.asarray(corner_lats, dtype=np.float64)

    def to_mesh(self) -> axis_py.Mesh:
        """Build a projected mesh (when proj_string is set) or an explicit-corner mesh.

        Without explicit corners, the selected corner_policy synthesizes them
        from the center arrays.
        """
        if self.proj_string:
            return axis_py.make_projected_mesh(
                self.lons.shape[1],
                self.lons.shape[0],
                self.proj_string,
                self.lons.ravel(),
                self.lats.ravel(),
            )
        else:
            ny, nx = self.lons.shape
            if self.lats.shape != self.lons.shape:
                raise ValueError("curvilinear longitude and latitude arrays must have matching shapes")
            policies = {
                "require_explicit": axis_py.CornerPolicy.RequireExplicit,
                "gaussian_lat_lon": axis_py.CornerPolicy.GaussianLatLon,
                "rectilinear_midpoint": axis_py.CornerPolicy.RectilinearMidpoint,
                "curvilinear_approximate": axis_py.CornerPolicy.CurvilinearApproximate,
            }
            try:
                policy = policies[self.corner_policy]
            except KeyError as exc:
                raise ValueError(f"unknown corner_policy {self.corner_policy!r}; expected one of {tuple(policies)}") from exc
            if (self.corner_lons is None) != (self.corner_lats is None):
                raise ValueError("corner_lons and corner_lats must be provided together")
            if self.corner_lons is not None:
                assert self.corner_lats is not None
                expected = (ny + 1) * (nx + 1)
                if self.corner_lons.size != expected or self.corner_lats.size != expected:
                    raise ValueError(f"explicit corner arrays must contain {(ny + 1)} by {(nx + 1)} values")
                grid = axis_py.StructuredGrid(nx, ny, self.lons.ravel(), self.lats.ravel(), axis_py.CoordinateSystem.SphericalDeg)
                grid.set_corners(self.corner_lons.ravel(), self.corner_lats.ravel())
                return grid.to_unstructured(
                    policy,
                    axis_py.LongitudePeriodicity(
                        self.longitude_periodic,
                        self.longitude_period,
                        _longitude_direction(self.lons, self.longitude_period),
                    ),
                )
            return _structured_mesh_from_centers(
                self.lons,
                self.lats,
                policy=policy,
                longitude_periodic=self.longitude_periodic,
                longitude_period=self.longitude_period,
            )


class ReducedGaussianGrid(Geometry):
    """Latitude-dependent longitude rows converted to mixed-arity CSR cells."""

    def __init__(
        self,
        latitude_bounds: np.ndarray,
        longitude_bounds_by_row: list[np.ndarray],
        *,
        longitude_periodic: bool = True,
        longitude_period: float = 360.0,
        increasing: bool = True,
        conforming: bool = True,
    ):
        """Store shared latitude bounds and one longitude-bound vector per row."""
        self.latitude_bounds = np.asarray(latitude_bounds, dtype=np.float64)
        self.longitude_bounds_by_row = [np.asarray(row, dtype=np.float64) for row in longitude_bounds_by_row]
        self.longitude_periodic = bool(longitude_periodic)
        self.longitude_period = float(longitude_period)
        self.increasing = bool(increasing)
        self.conforming = bool(conforming)

    def to_mesh(self) -> axis_py.Mesh:
        """Emit mixed-arity CSR cells honoring the row's latitude band extent."""
        return axis_py.make_reduced_gaussian_mesh(
            self.latitude_bounds,
            self.longitude_bounds_by_row,
            self.longitude_periodic,
            self.longitude_period,
            self.increasing,
            self.conforming,
        )


class MultiFaceGrid(Geometry):
    """Explicitly connected structured faces, suitable for cubed-sphere layouts.

    Each face dictionary contains ``ni``, ``nj``, and flattened ``node_coords``
    with shape ``((ni+1)*(nj+1), 2 or 3)``. Connections name face/edge pairs
    and whether the second edge's vertex order is reversed. Optional vertex
    equivalence groups contain ``(face, i, j)`` triples for multi-face corners.
    """

    def __init__(
        self,
        faces: list[dict],
        connections: list[dict],
        *,
        coordinate_system: axis_py.CoordinateSystem = axis_py.CoordinateSystem.SphericalDeg,
        vertex_equivalences: list[list[tuple[int, int, int]]] | None = None,
    ):
        """Store face dictionaries, connection dictionaries, and corner equivalences."""
        self.faces = faces
        self.connections = connections
        self.coordinate_system = coordinate_system
        self.vertex_equivalences = vertex_equivalences or []

    def to_mesh(self) -> axis_py.Mesh:
        """Merge equivalent corner nodes and emit one CSR mesh across all faces."""
        return axis_py.make_multiface_mesh(self.faces, self.connections, self.coordinate_system, self.vertex_equivalences)


class UnstructuredMesh(Geometry):
    """
    Represent an arbitrary unstructured polygon grid (e.g. MPAS, FVCOM, SCRIP).
    """

    def __init__(
        self,
        node_coords: np.ndarray,
        connectivity_offsets: np.ndarray,
        connectivity_indices: np.ndarray,
    ):
        """Store Fortran-ordered node coordinates and zero-based CSR connectivity."""
        self.coords = np.asfortranarray(node_coords, dtype=np.float64)
        self.offsets = np.asarray(connectivity_offsets, dtype=np.int64)
        self.indices = np.asarray(connectivity_indices, dtype=np.int64)

    def to_mesh(self) -> axis_py.Mesh:
        """Pass the CSR arrays straight to the engine mesh builder."""
        return axis_py.make_ugrid_mesh(self.coords, self.offsets, self.indices)


class RuleGeometry(Geometry):
    """
    Geometry generated purely from abstract mathematical rules.
    """

    def __init__(self, config: dict):
        """Store the rule specification consumed by the engine generator."""
        self.config = config

    def to_mesh(self) -> axis_py.Mesh:
        """Generate the mesh from abstract rules (e.g. regular lat/lon tiling)."""
        return axis_py.generate_mesh_from_rules(self.config)


class GridFactory:
    """
    Convenience factory to convert high-level containers to Geometry classes.
    """

    @staticmethod
    def from_xarray(
        ds: xr.Dataset | xr.DataArray,
        lon_var: str | None = None,
        lat_var: str | None = None,
        method: str | None = None,
        *,
        periodic: bool = False,
        longitude_period: float = 360.0,
    ) -> Geometry:
        """Build AXIS geometry from a labeled xarray container."""
        if lon_var and lat_var:
            lons = _geographic_values(ds[lon_var])
            lats = _geographic_values(ds[lat_var])
            geometry = RectilinearGrid if lons.ndim == 1 else CurvilinearGrid
            return geometry(lons, lats, longitude_periodic=periodic, longitude_period=longitude_period)
        return XarrayGeometry(ds, method=method, periodic=periodic, longitude_period=longitude_period)

    @staticmethod
    def from_dict(mapping: dict, *, periodic: bool = False, longitude_period: float = 360.0) -> Geometry:
        """Build AXIS geometry from lon/lat or lons/lats coordinate arrays."""
        lons = np.asarray(mapping.get("lon") if mapping.get("lon") is not None else mapping.get("lons"))
        lats = np.asarray(mapping.get("lat") if mapping.get("lat") is not None else mapping.get("lats"))
        geometry = RectilinearGrid if lons.ndim == 1 else CurvilinearGrid
        return geometry(lons, lats, longitude_periodic=periodic, longitude_period=longitude_period)
