# CONF tutorial: read a YAML value

Build a small C++ program that parses YAML and reads an integer. You need CMake 3.21 or newer, a C++20 compiler, and yaml-cpp. The instructions below let CONF's CMake project fetch yaml-cpp, so they require network access; consult the [library guide](../../generated/conf/index.md) for system-package options.

From the HELM repository root, create a temporary example directory:

```sh
conf_example_dir=$(mktemp -d)
cat > "$conf_example_dir/main.cpp" <<'CPP'
#include <conf/conf.hpp>
#include <iostream>

int main() {
    auto config = conf::Config::from_string("answer: 42\n");
    std::cout << config.at("answer").as_int() << '\n';
}
CPP
cat > "$conf_example_dir/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.21)
project(conf_tutorial LANGUAGES CXX)
set(CONF_BUILD_FORTRAN OFF CACHE BOOL "" FORCE)
set(CONF_BUILD_TESTING OFF CACHE BOOL "" FORCE)
add_subdirectory("${HELM_ROOT}/libs/conf" conf-build)
add_executable(conf_tutorial main.cpp)
target_compile_features(conf_tutorial PRIVATE cxx_std_20)
target_link_libraries(conf_tutorial PRIVATE HELM::CONF)
CMAKE
```

Configure, build, and run it:

```sh
cmake -S "$conf_example_dir" -B "$conf_example_dir/build" -DHELM_ROOT="$PWD"
cmake --build "$conf_example_dir/build" --target conf_tutorial
"$conf_example_dir/build/conf_tutorial"
```

Expected output:

```text
42
```

`Config` owns the parsed configuration. `at` resolves the key and `as_int` converts the scalar; missing keys and invalid conversions can raise errors. Keep the configuration alive while using its values. See the [how-to](how-to.md) and [API reference](reference.md) for error handling and other value types.

When finished, remove the temporary directory with `rm -rf "$conf_example_dir"` after confirming that it names the directory created above.
