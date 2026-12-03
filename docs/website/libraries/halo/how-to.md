# HALO how-to: Exchange structured-grid halos

Follow the structured exchange section of the library guide to create a plan and execute an exchange. Run with the required MPI ranks and make the input layout, neighbors, and boundary behavior explicit. The structured exchange tests illustrate blocking and asynchronous exchanges.

## Build and integrate

The [Library guide](../../generated/halo/index.md) lists prerequisites, CMake options, and downstream integration. Configure only the optional interfaces and dependencies your application needs. Run the tests after changing the build configuration; the [tutorial](tutorial.md) shows the commands.

See the [worked source example](https://github.com/NOAA-EMC/HELM/blob/develop/libs/halo/tests/test_structured_exchange.cpp) and the [API reference](reference.md) for exact interfaces and constraints.

## Wait for asynchronous exchange

For `exchange_structured_async`, keep the plan and field alive while the returned handle is outstanding. Perform independent interior work, then call `handle.wait()` before consuming the updated halo. Verify rank topology, halo widths, layout, and MPI support for the chosen host or device memory path.
