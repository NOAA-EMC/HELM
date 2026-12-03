# SPAN how-to: Wrap an existing field

Construct a `FieldView` over valid storage with the correct extents and memory location. Retain ownership of the backing allocation outside the view and observe the synchronization rules before reading or writing from another memory space. The construction tests cover null pointers and invalid extents.

## Build and integrate

The [Library guide](../../generated/span/index.md) lists prerequisites, CMake options, and downstream integration. Configure only the optional interfaces and dependencies your application needs. Run the tests after changing the build configuration; the [tutorial](tutorial.md) shows the commands.

See the [worked source example](https://github.com/NOAA-EMC/HELM/blob/develop/libs/span/tests/test_fieldview_unit.cpp) and the [API reference](reference.md) for exact interfaces and constraints.

## Check a view before use

The `FieldViewConstruction.HostOnlyRank1` test checks `valid()`, `host_data()`, `size()`, and `extent(0)`. Use these accessors to check the view you constructed; a host-only view has no device pointer. Keep the owner alive and use the library's coherency mechanisms when data moves between host and device.
