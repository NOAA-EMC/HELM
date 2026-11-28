# DAGR how-to: Validate a pipeline configuration

Start with the valid minimal configuration in the YAML parser tests. Adapt its streams and paths, then validate it through the parser before running a pipeline. The same tests demonstrate failures for missing files, malformed YAML, and invalid stream settings.

## Build and integrate

The [Library guide](../../generated/dagr/index.md) lists prerequisites, CMake options, and downstream integration. Configure only the optional interfaces and dependencies your application needs. Run the tests after changing the build configuration; the [tutorial](tutorial.md) shows the commands.

See the [worked source example](https://github.com/NOAA-EMC/HELM/blob/develop/libs/dagr/tests/test_yaml_parser.cpp) and the [API reference](reference.md) for exact interfaces and constraints.

## Diagnose a rejected pipeline

Check the path and YAML syntax first, then inspect each stream's required fields. The parser tests exercise empty dataset paths and zero or negative snapshot intervals. Inspect the dependency endpoints and graph tests when changing task ordering; successful parsing alone does not prove a complete simulation can execute.
