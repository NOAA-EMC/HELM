# AMIO

**Asynchronous multidimensional I/O**

AMIO provides C and Fortran interfaces for moving multidimensional model data between an application and supported storage backends. Its write path can stage data for background processing, allowing applications to separate data production from completion of I/O.

## What you can do

- Write and read named fields using dataset, shape, and data-type descriptors.
- Work with NetCDF-4, Zarr, and GRIB2 backends when their dependencies and corresponding support are available in the build.
- Use region-based operations or MPI-aware workflows when a model distributes data across ranks.

## Before you begin

Backend availability and parallel I/O behavior depend on the build and storage environment. Check return codes, wait or flush as appropriate, and close datasets before finalizing.

For prerequisites, build options, and integration details, see the [AMIO build, configuration, and backend guide](../../generated/amio/index.md).

## Explore the documentation

- [Tutorials](tutorial.md) — Trace a NetCDF write and learn where data is staged and completed.
- [How-to guides](how-to.md) — Prepare a manifest and write a dataset, including parallel-write guidance.
- [Explanation](explanation.md) — Understand how asynchronous staging separates a model from storage work.
- [Reference](reference.md) — Find the C and Fortran interfaces, build options, and backend guidance.

## API

- [Native API reference](../../generated/api/amio/index.md) — generated from public source declarations and comments.
