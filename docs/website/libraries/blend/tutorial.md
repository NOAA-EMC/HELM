# BLEND tutorial: blend a pair of arrays

Build a small C++ program using BLEND. You need CMake 3.21 or newer, a C++20 compiler, and a host-enabled Kokkos installation available to CMake. The [library guide](../../generated/blend/index.md) describes the development container and prerequisites.

From the HELM repository root, create an isolated example:

```sh
example_dir=$(mktemp -d)
cat > "$example_dir/main.cpp" <<'CPP'
#include <Kokkos_Core.hpp>
#include <blend/helm_math_blend.hpp>
#include <iostream>

int main(int argc, char** argv) {
    Kokkos::ScopeGuard guard(argc, argv);
    double left[] = {0, 2};
    double right[] = {4, 6};
    double output[] = {0, 0};
    span::FieldView a(left, 2), b(right, 2), result(output, 2);
    blend::LinearBlendKernel::apply(a, b, result, 0.25);
    Kokkos::fence();
    std::cout << output[0] << " " << output[1] << "\n";
}
CPP
cat > "$example_dir/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.21)
project(blend_tutorial LANGUAGES CXX)
add_subdirectory("${HELM_ROOT}/libs/blend" blend-build)
add_executable(blend_tutorial main.cpp)
target_compile_features(blend_tutorial PRIVATE cxx_std_20)
target_link_libraries(blend_tutorial PRIVATE HELM::BLEND)
CMAKE
```

Configure, build, and run the program. Set `CMAKE_PREFIX_PATH` if CMake cannot find Kokkos:

```sh
cmake -S "$example_dir" -B "$example_dir/build" -DHELM_ROOT="$PWD"
cmake --build "$example_dir/build" --target blend_tutorial
"$example_dir/build/blend_tutorial"
```

Expected output:

```text
1 3
```

This example uses a host execution space because its arrays live on the host. The caller owns all three arrays and keeps them alive until the kernel finishes. Continue with the [how-to](how-to.md) and [reference](reference.md). Remove the temporary directory when finished after confirming `example_dir` identifies the directory created above.
