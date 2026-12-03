# BLEND how-to: Choose a blending kernel

Use `LinearBlendKernel` for weighted interpolation and `StepBlendKernel` for step selection. Provide compatible Kokkos views and keep their backing storage alive for the operation. The linear test demonstrates the formula and mismatched extents.

## Build and integrate

The [Library guide](../../generated/blend/index.md) lists prerequisites, CMake options, and downstream integration. Configure only the optional interfaces and dependencies your application needs. Run the tests after changing the build configuration; the [tutorial](tutorial.md) shows the commands.

See the [worked source example](https://github.com/NOAA-EMC/HELM/blob/develop/libs/blend/tests/test_linear_blend.cpp) and the [API reference](reference.md) for exact interfaces and constraints.

## Check the output

For inputs `{0, 2}` and `{4, 6}`, a linear fraction of `0.25` gives `{1, 3}`. The kernel writes the supplied target; make its extent equal to both input extents. Fence the Kokkos execution before inspecting results on the host, as the test does.
