# LOGS how-to: Write rank-aware records

Initialize MPI and configure LOGS as shown in the library guide before emitting records. Select severity deliberately and retain enough context to identify the calling operation. The rank-stamping tests show how the configured rank appears in records.

## Build and integrate

The [Library guide](../../generated/logs/index.md) lists prerequisites, CMake options, and downstream integration. Configure only the optional interfaces and dependencies your application needs. Run the tests after changing the build configuration; the [tutorial](tutorial.md) shows the commands.

See the [worked source example](https://github.com/NOAA-EMC/HELM/blob/develop/libs/logs/tests/test_rank_stamping.cpp) and the [API reference](reference.md) for exact interfaces and constraints.

## Set severity and context

The library guide demonstrates `logger.set_threshold(logs::Severity_Level::INFO)` and `logs::Scoped_Context` around an operation. Records below the configured threshold are filtered; include actionable operation context in records that remain. A fatal severity can terminate a distributed job, so reserve it for unrecoverable conditions.
