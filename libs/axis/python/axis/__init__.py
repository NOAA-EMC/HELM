# SPDX-License-Identifier: Apache-2.0
"""
AXIS Python package — stateless, high-performance spatial regridding for xarray.
"""
# ruff: noqa: I001

# Import axis_py FIRST using relative import to completely avoid partially initialized circular issues
from . import axis_py  # noqa: F401

# Register the custom .axis xarray accessor
from . import accessors  # noqa: F401
from .grid import (
    CurvilinearGrid,
    GaussianGrid,
    Geometry,
    GridFactory,
    MultiFaceGrid,
    RectilinearGrid,
    ReducedGaussianGrid,
    UnstructuredMesh,
    RuleGeometry,
)
from .conservative_vertical import ConservativeVerticalRegridder, regrid_tracer_3d
from .regridder import Regridder
from .distributed_regridder import DistributedRegridder, MeshTile
from .vector import VectorRegridder
from .vertical import VerticalRegridder, regrid_3d

# Expose C++ Mesh construction and Matrix serialization APIs directly on the axis package
from .axis_py import (
    LineType,
    BoundaryModel,
    CoordinateSystem,
    CornerPolicy,
    LongitudePeriodicity,
    Matrix,
    Mesh,
    Method,
    NormType,
    UnmappedAction,
    adjust_by_fraction,
    apply_weights,
    batch_apply,
    detect_rectilinear_grid,
    detect_regular_grid,
    detect_tripolar_grid,
    generate_vector_weights,
    make_named_mesh,
    make_multiface_mesh,
    make_projected_mesh,
    make_regular_mesh,
    make_reduced_gaussian_mesh,
    make_ugrid_mesh,
    reconstruct_gradient,
    write_gmsh,
)
from .point_registration import PointRegistration, index_cubed_sphere, index_latlon_grid
from .point_locator import (
    DistributedPointLocator,
    NearestCellLocator,
    NearestCellResult,
    PointLocationResult,
    PointLocationStatus,
    PointLocator,
)

__all__ = [
    "DistributedRegridder",
    "MeshTile",
    "Regridder",
    "Geometry",
    "RectilinearGrid",
    "CurvilinearGrid",
    "GaussianGrid",
    "ReducedGaussianGrid",
    "MultiFaceGrid",
    "UnstructuredMesh",
    "RuleGeometry",
    "GridFactory",
    "VectorRegridder",
    "VerticalRegridder",
    "ConservativeVerticalRegridder",
    "regrid_tracer_3d",
    "regrid_3d",
    "Mesh",
    "Matrix",
    "PointLocator",
    "NearestCellLocator",
    "NearestCellResult",
    "PointRegistration",
    "index_cubed_sphere",
    "index_latlon_grid",
    "DistributedPointLocator",
    "PointLocationResult",
    "PointLocationStatus",
    "make_regular_mesh",
    "make_projected_mesh",
    "make_ugrid_mesh",
    "make_named_mesh",
    "make_reduced_gaussian_mesh",
    "make_multiface_mesh",
    "apply_weights",
    "batch_apply",
    "write_gmsh",
    "reconstruct_gradient",
    "detect_tripolar_grid",
    "detect_regular_grid",
    "detect_rectilinear_grid",
    "adjust_by_fraction",
    "generate_vector_weights",
    "Method",
    "NormType",
    "UnmappedAction",
    "LineType",
    "CoordinateSystem",
    "BoundaryModel",
    "CornerPolicy",
    "LongitudePeriodicity",
]
