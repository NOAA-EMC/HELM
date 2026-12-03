# AMIO how-to: Write and read a dataset

Use the C example in the library guide to initialize the core, open a dataset, write a variable, flush, and close it. Configure a working manifest and backend first; check each returned status in application code. For MPI shared-dataset output, consult the parallel-writes guide before choosing the writer layout.

## Build and integrate

The [Library guide](../../generated/amio/index.md) lists prerequisites, CMake options, and downstream integration. Configure only the optional interfaces and dependencies your application needs. Run the tests after changing the build configuration; the [tutorial](tutorial.md) shows the commands.

See the [worked source example](https://github.com/NOAA-EMC/HELM/blob/develop/docs/AMIO-parallel-writes.md) and the [API reference](reference.md) for exact interfaces and constraints.

## Choose and verify a backend

Start with a manifest matching the intended dataset and an enabled backend. The repository includes NetCDF, Zarr, and GRIB examples and manifests under `libs/amio/examples/`; backend support and external dependencies depend on the build. For parallel writes, follow the shared-dataset guide's communicator and writer requirements. Check return codes and complete pending operations before closing the dataset.
