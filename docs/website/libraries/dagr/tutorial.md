# DAGR tutorial: parse a pipeline

Create a small program that reads a pipeline configuration and reports its streams, tasks, and dependencies. This exercises DAGR's parser; it does not run the tasks or open the dataset. You need a C++20 compiler, CMake 3.21 or newer, MPI, and yaml-cpp. The example uses CONF's default CMake dependency setup, which fetches yaml-cpp when it is not already available.

From the HELM checkout root, create a temporary project:

```sh
dagr_example_dir=$(mktemp -d)
cat > "$dagr_example_dir/pipeline.yaml" <<'YAML'
streams:
  - name: temperature
    temporal_profile: linear
    out_of_bounds_policy: clamp
    dataset_path: /data/temp.zarr
    snapshot_interval: 86400s
tasks:
  - name: fetch_temp
  - name: regrid_temp
dependencies:
  - from: fetch_temp
    to: regrid_temp
YAML
cat > "$dagr_example_dir/main.cpp" <<'CPP'
#include <dagr/pipeline_config.hpp>
#include <iostream>

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    const auto config = dagr::parse_pipeline(argv[1]);
    std::cout << config.streams.at(0).name << " "
              << config.task_names.size() << " " << config.edges.size() << '\n';
}
CPP
cat > "$dagr_example_dir/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.21)
project(dagr_tutorial LANGUAGES CXX)
set(CONF_BUILD_FORTRAN OFF CACHE BOOL "" FORCE)
set(CONF_BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(LOGS_BUILD_TESTING OFF CACHE BOOL "" FORCE)
add_subdirectory("${HELM_ROOT}/libs/conf" conf-build)
add_subdirectory("${HELM_ROOT}/libs/logs" logs-build)
add_executable(dagr_tutorial main.cpp
    "${HELM_ROOT}/libs/dagr/src/parse_pipeline.cpp"
    "${HELM_ROOT}/libs/dagr/src/logging.cpp")
target_compile_features(dagr_tutorial PRIVATE cxx_std_20)
target_include_directories(dagr_tutorial PRIVATE
    "${HELM_ROOT}/libs/dagr/include" "${HELM_ROOT}/libs/tick/include")
target_link_libraries(dagr_tutorial PRIVATE HELM::CONF HELM::LOGS)
CMAKE
cmake -S "$dagr_example_dir" -B "$dagr_example_dir/build" -DHELM_ROOT="$PWD"
cmake --build "$dagr_example_dir/build" --target dagr_tutorial
"$dagr_example_dir/build/dagr_tutorial" "$dagr_example_dir/pipeline.yaml"
```

The program prints `temperature 2 1`: one named stream, two tasks, and one dependency. The dataset path is an example and is not opened by this parser exercise. Invalid YAML or pipeline fields can cause parsing to fail; see the [how-to](how-to.md) for examples. Remove the temporary project after confirming `dagr_example_dir` identifies the directory created above.
