# AXIS

**Spatial interpolation and regridding**

AXIS generates interpolation weights and applies them to Earth-system fields. It supports native and Python workflows, so a model can prepare a source and destination grid, generate weights, and apply them to compatible data.

## What you can do

- Choose among nearest, bilinear, bicubic, patch, and first- or second-order conservative methods.
- Use masks, grid geometry, and selected normalization options when constructing weights.
- Use C++, Fortran, or Python interfaces; Python integrates with xarray and optionally Dask.

## Before you begin

Method, geometry, masks, and normalization affect scientific results. Validate choices against the grids and variables in your application; Dask core chunks must fit worker memory.

For prerequisites, build options, and integration details, see the [AXIS installation, methods, and usage guide](../../generated/axis/index.md).

## Explore the documentation

- [Tutorials](tutorial.md) — Follow a masking test from source cells to generated weights.
- [How-to guides](how-to.md) — Regrid an xarray field and prepare Dask-backed inputs.
- [Explanation](explanation.md) — Understand the separation between grids, weight generation, and application.
- [Reference](reference.md) — Find native and Python interfaces and source-based API descriptions.

## API

- [Native API reference](../../generated/api/axis/index.md) — generated from public source declarations and comments.
- [Python API reference](../../axis/python/index.md) — generated from the Python source.
