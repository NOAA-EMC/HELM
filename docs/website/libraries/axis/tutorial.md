# AXIS tutorial: create and inspect a regular mesh

Create a small regular latitude–longitude mesh and inspect the grid detected by AXIS. You need Python 3.10 or newer, a C++20 compiler, CMake, MPI, and the native build dependencies described in the [AXIS installation guide](../../generated/axis/index.md). Installing AXIS may fetch dependencies and requires network access if they are not already installed.

From `libs/axis` in a HELM checkout, create an isolated environment and build the Python package:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
```

Create and inspect a 10-by-5 mesh:

```sh
python - <<'PY'
import axis

mesh = axis.make_regular_mesh(10, 5, 0.0, -90.0, 36.0, 36.0)
info = axis.detect_regular_grid(mesh)
print(info["is_regular"], info["ni"], info["nj"])
PY
```

Expected output:

```text
True 10 5
```

The arguments describe the number of cells and regular coordinate spacing in longitude and latitude. This example inspects a mesh; it does not generate interpolation weights or establish that a particular regridding method is appropriate. See the [how-to](how-to.md) for applying regridding and the [Python reference](../../axis/python/index.md) for available interfaces. When finished, run `deactivate` to leave the environment.
