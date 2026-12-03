# TICK how-to: Create and combine durations

Include `<tick/tick.hpp>` and use the duration factories such as `tick::seconds` and `tick::minutes`. Use time points for absolute offsets and durations for intervals. The duration tests demonstrate factory values, arithmetic, overflow, and division by zero.

## Build and integrate

The [Library guide](../../generated/tick/index.md) lists prerequisites, CMake options, and downstream integration. Configure only the optional interfaces and dependencies your application needs. Run the tests after changing the build configuration; the [tutorial](tutorial.md) shows the commands.

See the [worked source example](https://github.com/NOAA-EMC/HELM/blob/develop/libs/tick/tests/test_duration.cpp) and the [API reference](reference.md) for exact interfaces and constraints.

## Check units and overflow

Factories such as `tick::seconds(1)` return durations, and `nanos()` exposes their integer nanoseconds. Before multiplying durations or converting long time spans, account for the finite `int64_t` range. The duration tests cover overflow and division by zero.
