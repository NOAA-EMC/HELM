# TICK tutorial: compare durations

In this tutorial you will compile a small C++ program that combines durations and prints the result in nanoseconds. You need a C++20 compiler and a HELM checkout. TICK's duration types use the C++ standard library; this example needs no external libraries.

From the repository root, create a temporary source file:

```sh
cat > /tmp/helm-tick-tutorial.cpp <<'CPP'
#include <iostream>
#include <tick/duration.hpp>

int main() {
    const auto interval = tick::minutes(1) + tick::seconds(30);
    std::cout << interval.nanos() << " nanoseconds\n";
}
CPP
```

Compile and run it:

```sh
c++ -std=c++20 -I libs/tick/include /tmp/helm-tick-tutorial.cpp -o /tmp/helm-tick-tutorial
/tmp/helm-tick-tutorial
```

Expected output:

```text
90000000000 nanoseconds
```

`minutes` and `seconds` both create durations; addition returns another duration. The result is 90 seconds represented as integer nanoseconds. The representation has a finite range, and arithmetic can report overflow. See the [TICK how-to](how-to.md) and [API reference](reference.md) for more types and operations.

Remove the temporary files when finished:

```sh
rm /tmp/helm-tick-tutorial.cpp /tmp/helm-tick-tutorial
```
