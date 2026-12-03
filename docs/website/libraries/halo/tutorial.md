# HALO tutorial: exchange a field between MPI ranks

Build and run the repository's MPAS-style adapter example. It constructs a ring of MPI neighbors, exchanges a flat field buffer, and prints a received value on each rank. You need CMake 3.21 or newer, a C++20 compiler, MPI, and a host-enabled Kokkos installation discoverable by CMake. See the [library guide](../../generated/halo/index.md) for prerequisites.

From the HELM checkout root, create a temporary CMake project:

```sh
halo_example_dir=$(mktemp -d)
cat > "$halo_example_dir/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.21)
project(halo_tutorial LANGUAGES CXX)
set(HALO_BUILD_FORTRAN OFF CACHE BOOL "" FORCE)
set(HALO_BUILD_TESTING OFF CACHE BOOL "" FORCE)
add_subdirectory("${HELM_ROOT}/libs/halo" halo-build)
add_executable(halo_tutorial "${HELM_ROOT}/libs/halo/examples/mpas_adapter.cpp")
target_compile_features(halo_tutorial PRIVATE cxx_std_20)
target_link_libraries(halo_tutorial PRIVATE HELM::HALO)
CMAKE
cmake -S "$halo_example_dir" -B "$halo_example_dir/build" -DHELM_ROOT="$PWD"
cmake --build "$halo_example_dir/build" --target halo_tutorial
mpirun -n 2 "$halo_example_dir/build/halo_tutorial"
```

Each rank prints a line beginning `[Rank 0]` or `[Rank 1]` containing `First received cell value`; their order can vary. Container and cluster MPI launchers may need additional settings. The program initializes MPI and Kokkos and finalizes them after the exchange.

Open `libs/halo/examples/mpas_adapter.cpp` to follow the neighbor lists, `Halo_Plan`, send and receive regions, and blocking exchange. The example provides its own synthetic data; it does not require an MPAS dataset. Remove the temporary project after confirming `halo_example_dir` identifies the directory created above. Continue with the [how-to](how-to.md) for structured exchange.
