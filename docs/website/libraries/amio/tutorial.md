# AMIO tutorial: explore staging and payload integrity

This tutorial builds AMIO, runs its tests, and uses an existing test to explore staging and payload integrity. You need Docker and Docker Compose and a HELM checkout; building the development image downloads dependencies. Some tests require the library-specific dependencies described in the [Library guide](../../generated/amio/index.md).

From the repository root, start and enter the development container:

```sh
docker compose up -d --build
docker compose exec helm-dev bash
```

Inside the container, configure the library with its test suite, build it, and run the tests:

```sh
cd /workspace/helm-project/libs/amio
cmake -S . -B build -DAMIO_BUILD_TESTING=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

A successful run reports no failed tests. Open `libs/amio/tests/unit/test_payload_integrity.cpp` in your checkout and examine the setup, operation, and assertions for staging and payload integrity. Change an input in a local experiment, rebuild, and compare the observed result with the test's expectation. Restore your experiment afterwards.

## Follow a write from input to storage

Open `libs/amio/examples/c/example_netcdf4_write.c` and the accompanying `examples/manifests/netcdf4_manifest.yaml`. Identify the dataset and variable names, the shape and type of the supplied buffer, and the calls that open, write, flush, and close the dataset. The manifest and the configured backend must agree with the example; NetCDF support must be available in the build.

Build the example with `AMIO_BUILD_EXAMPLES=ON`. From `libs/amio` in the container, run:

```sh
cmake -S . -B build -DAMIO_BUILD_EXAMPLES=ON
cmake --build build --target example_netcdf4_write_c
amio_example_dir=$(mktemp -d)
printf '%s\n' "$amio_example_dir"
mkdir -p "$amio_example_dir/examples/manifests"
cp examples/manifests/netcdf4_manifest.yaml "$amio_example_dir/examples/manifests/"
amio_example_bin="$PWD/build/examples/example_netcdf4_write_c"
(cd "$amio_example_dir" && "$amio_example_bin")
```

The program opens `examples/manifests/netcdf4_manifest.yaml` relative to its working directory. The copied manifest names `output_netcdf4.nc`, so the output is created in the temporary directory printed by `printf '%s\n' "$amio_example_dir"`. On success the example prints `Done! Temperature field written to NetCDF-4.` Inspect the resulting file with a NetCDF tool and compare its temperature field with the program's input. Treat the write call and completion as separate events: follow the example's error handling and wait or flush before consuming the output or closing resources. The example is a real file-writing program; run it only in a directory where its output can be created safely.

When finished, exit the shell and run `docker compose down` from the repository root. Continue with the [AMIO how-to](how-to.md) or its [API reference](reference.md).
