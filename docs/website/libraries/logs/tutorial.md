# LOGS tutorial: emit a rank-aware message

Build a small MPI program that configures a logger and writes a message. You need a C++20 compiler, CMake 3.21 or newer, and an MPI implementation with C++ support.

From the HELM checkout root, create a temporary project:

```sh
logs_example_dir=$(mktemp -d)
cat > "$logs_example_dir/main.cpp" <<'CPP'
#include <logs/logs.hpp>
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    {
        logs::Logger logger;
        logger.configure_communicator(MPI_COMM_WORLD);
        logger.log(logs::Severity_Level::INFO, "Hello from LOGS");
    }
    MPI_Finalize();
}
CPP
cat > "$logs_example_dir/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.21)
project(logs_tutorial LANGUAGES CXX)
set(LOGS_BUILD_TESTING OFF CACHE BOOL "" FORCE)
add_subdirectory("${HELM_ROOT}/libs/logs" logs-build)
add_executable(logs_tutorial main.cpp)
target_link_libraries(logs_tutorial PRIVATE HELM::LOGS)
CMAKE
cmake -S "$logs_example_dir" -B "$logs_example_dir/build" -DHELM_ROOT="$PWD"
cmake --build "$logs_example_dir/build" --target logs_tutorial
"$logs_example_dir/build/logs_tutorial"
```

The log line contains `[RANK:0000]`, `[INFO]`, and `Hello from LOGS`. LOGS defaults to standard error when no sink is configured. The logger is destroyed before MPI is finalized. MPI installations can add other output.

To explore multiple ranks, run `mpirun -n 2 "$logs_example_dir/build/logs_tutorial"`; expect a line from ranks 0 and 1, in an unspecified order. MPI launchers may require additional environment settings in containers. Remove the temporary project after confirming `logs_example_dir` points to the directory created above. See the [how-to](how-to.md) for severity and context.
