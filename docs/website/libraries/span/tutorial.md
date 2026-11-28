# SPAN tutorial: wrap a host field

Build a small C++ program using SPAN. You need CMake 3.21 or newer, a C++20 compiler, and a host-enabled Kokkos installation available to CMake. The [library guide](../../generated/span/index.md) describes the development container and prerequisites.

From the HELM repository root, create an isolated example:

```sh
example_dir=$(mktemp -d)
cat > "$example_dir/main.cpp" <<'CPP'
#include <span/field_view.hpp>
#include <array>
#include <iostream>
#include <vector>

int main() {
    std::vector<double> values(3, 1.0);
    std::array<std::size_t, 1> extents = {values.size()};
    span::FieldView<double, 1> field(values.data(), extents);
    std::cout << field.valid() << " " << field.size() << "\n";
}
CPP
cat > "$example_dir/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.21)
project(span_tutorial LANGUAGES CXX)
add_subdirectory("${HELM_ROOT}/libs/span" span-build)
add_executable(span_tutorial main.cpp)
target_compile_features(span_tutorial PRIVATE cxx_std_20)
target_link_libraries(span_tutorial PRIVATE HELM::SPAN)
CMAKE
```

Configure, build, and run the program. Set `CMAKE_PREFIX_PATH` if CMake cannot find Kokkos:

```sh
cmake -S "$example_dir" -B "$example_dir/build" -DHELM_ROOT="$PWD"
cmake --build "$example_dir/build" --target span_tutorial
"$example_dir/build/span_tutorial"
```

Expected output:

```text
1 3
```

The vector owns the memory. The view observes it without taking ownership; keep the vector alive for the entire use of the view. Continue with the [how-to](how-to.md) and [reference](reference.md). Remove the temporary directory when finished after confirming `example_dir` identifies the directory created above.
