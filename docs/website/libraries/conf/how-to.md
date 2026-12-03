# CONF how-to: Read a typed YAML value

Use the library guide to build and link CONF. Load configuration using `conf::Config`, obtain a `conf::Value`, and convert it with `as_int()`. Handle missing keys and type errors at the application boundary; the value tests illustrate scalar, map, and sequence access.

## Build and integrate

The [Library guide](../../generated/conf/index.md) lists prerequisites, CMake options, and downstream integration. Configure only the optional interfaces and dependencies your application needs. Run the tests after changing the build configuration; the [tutorial](tutorial.md) shows the commands.

See the [worked source example](https://github.com/NOAA-EMC/HELM/blob/develop/libs/conf/tests/test_value.cpp) and the [API reference](reference.md) for exact interfaces and constraints.

## Distinguish missing and invalid values

`Config::at` reports a missing path; `Value::as_int()` reports a conversion failure. Check the node kind when accepting maps or sequences, and do not silently substitute a default unless your application defines one. Use the tests in `libs/conf/tests/test_value.cpp` and `test_error_model.cpp` to examine the documented error cases.
