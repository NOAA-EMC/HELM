# AXIS how-to: Regrid an xarray field

Install AXIS with the Python instructions in its library guide, open source and destination datasets, and use the `.axis.regrid_to` example. Select a method suitable for the field. With Dask, keep the source spatial core dimensions in a single chunk as described in the guide.

## Build and integrate

The [Library guide](../../generated/axis/index.md) lists prerequisites, CMake options, and downstream integration. Configure only the optional interfaces and dependencies your application needs. Run the tests after changing the build configuration; the [tutorial](tutorial.md) shows the commands.

See the [worked source example](../../generated/axis/masking.md) and the [API reference](reference.md) for exact interfaces and constraints.

## Prepare Dask-backed input

Keep complete horizontal source dimensions in one core chunk for each task, for example `field.chunk({"lat": -1, "lon": -1})` when those are the source dimension names. Only rechunk this way when a block fits worker memory. Independent dimensions can remain split. Install compatible AXIS native extensions on distributed workers and call `regridder.close()` when finished with the distributed client.
