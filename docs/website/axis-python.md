# AXIS Python API

These pages are generated from the Python source. See the [AXIS guide](https://github.com/NOAA-EMC/HELM/blob/develop/libs/axis/README.md)
for installation, compiled bindings, and usage examples.

::: axis.regridder.Regridder

::: axis.vertical.VerticalRegridder

::: axis.vector.VectorRegridder

## Grids and geometry

::: axis.grid.Geometry

::: axis.grid.GaussianGrid

::: axis.grid.ReducedGaussianGrid

::: axis.grid.MultiFaceGrid

::: axis.grid.RuleGeometry

::: axis.grid.GridFactory

::: axis.grid.RectilinearGrid

::: axis.grid.CurvilinearGrid

::: axis.grid.UnstructuredMesh

## Vertical interpolation

::: axis.conservative_vertical.ConservativeVerticalRegridder

::: axis.conservative_vertical.regrid_tracer_3d

::: axis.vertical.regrid_3d

## Compiled bindings

The exported extension provides, among others:

- `axis.make_regular_mesh(ni, nj, lon_start, lat_start, dlon, dlat)` creates a regular latitude–longitude mesh. `axis.detect_regular_grid(mesh)` reports detected dimensions and spacing.
- `axis.Mesh` exposes `n_nodes` and `n_cells`. `axis.Matrix` represents generated native weights.
- `axis.Method`, `axis.NormType`, `axis.UnmappedAction`, and `axis.LineType` select native options.


`axis.Mesh`, `axis.Matrix`, the `make_*_mesh` functions, and native weight functions are exported by the compiled `axis.axis_py` extension. Their Python signatures are not generated on this page; see the [AXIS library guide](generated/axis/index.md) and [native API](generated/api/axis/index.md) for the available source documentation.
