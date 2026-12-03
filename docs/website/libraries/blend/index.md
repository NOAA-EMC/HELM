# BLEND

**Stateless array blending**

BLEND supplies Kokkos-based kernels that combine two arrays using a caller-provided fraction. It performs element-wise blending; the caller decides which data and fraction to use.

## What you can do

- Use linear blending to interpolate between two values.
- Use step blending to select one input according to the supplied fraction.
- Operate on caller-owned views with matching extents.

## Before you begin

Keep the input and output storage valid while work runs, and fence before reading results on the host when required by the execution path.

For prerequisites, build options, and integration details, see the [BLEND build and integration guide](../../generated/blend/index.md).

## Explore the documentation

- [Tutorials](tutorial.md) — Work through a linear-blending test with known input and output values.
- [How-to guides](how-to.md) — Select a kernel and check array extents and results.
- [Explanation](explanation.md) — See how the kernels differ and why the caller supplies the fraction.
- [Reference](reference.md) — Find kernel declarations and build requirements.

## API

- [Native API reference](../../generated/api/blend/index.md) — generated from public source declarations and comments.
