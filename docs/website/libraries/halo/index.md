# HALO

**MPI communication and halo exchange**

HALO provides MPI communication primitives and reusable exchange plans for distributed fields. Its structured exchange interfaces work with multidimensional Kokkos views.

## What you can do

- Describe neighbors, extents, and halo widths in a structured exchange plan.
- Choose blocking or asynchronous exchange; asynchronous work returns a handle that can be waited on.
- Use persistent communication for repeated exchanges where its requirements are met.

## Before you begin

Choose neighbor topology, memory layout, and host or device communication based on the application and MPI implementation. Wait for an asynchronous exchange before consuming updated halos.

For prerequisites, build options, and integration details, see the [HALO build, structured exchange, and integration guide](../../generated/halo/index.md).

## Explore the documentation

- [Tutorials](tutorial.md) — Follow a four-rank structured exchange test and its boundary checks.
- [How-to guides](how-to.md) — Create a structured exchange and wait for asynchronous completion.
- [Explanation](explanation.md) — Understand reusable plans, neighbors, and halo regions.
- [Reference](reference.md) — Find C++ communication interfaces and available Fortran bindings.

## API

- [Native API reference](../../generated/api/halo/index.md) — generated from public source declarations and comments.
