# How-to guides

## Build or consume a library

Each library has its own CMake project. Find its prerequisites, build options,
test commands, and downstream integration instructions in the
[library guides](libraries.md). Options differ by library; do not assume a
flag from one project applies to another.

## Use AXIS for regridding

The [AXIS README](https://github.com/NOAA-EMC/HELM/blob/develop/libs/axis/README.md)
covers Python installation, xarray accessors, weight reuse, Dask execution,
and C++ and Fortran interfaces. Additional guides cover
[mesh construction](generated/axis/mesh_construction.md),
[weight generation](generated/axis/weight_generation.md),
[masking](generated/axis/masking.md), and
[distributed execution](generated/axis/distributed.md).
Check examples against the source for the version you use.

## Write data in parallel with AMIO

See the [parallel writes guide](https://github.com/NOAA-EMC/HELM/blob/develop/docs/AMIO-parallel-writes.md)
and [AMIO examples](https://github.com/NOAA-EMC/HELM/tree/develop/libs/amio/examples)
for backend and execution requirements.
