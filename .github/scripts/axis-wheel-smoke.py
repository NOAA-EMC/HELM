"""Exercise the installed wheel outside the source package."""

import importlib.metadata
import re
import shutil
import subprocess
import sys
from pathlib import Path

import axis
import numpy as np
import xarray as xr

# Check the extension and bundled libraries, including transitive dependencies
# reported by ldd. Repaired wheels must not carry an MPI runtime.
if len(sys.argv) == 1 and sys.platform in ("linux", "darwin"):
    package = Path(axis.__file__).resolve().parent
    libraries = [
        p
        for p in (
            *package.rglob("*.so"),
            *package.rglob("*.dylib"),
            *package.parent.glob("axis_regrid.libs/*.so*"),
            *package.parent.glob("axis_regrid.dylibs/*.dylib"),
        )
        if p.is_file()
    ]
    assert libraries, f"No native libraries found under {package}"
    for library in libraries:
        command = ["ldd", str(library)] if sys.platform == "linux" else ["otool", "-L", str(library)]
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        if re.search(r"\blib(?:mpi|mpich)(?:[_\-.]|$)", result.stdout, re.IGNORECASE):
            sys.exit(f"MPI dependency found in {library}:\n{result.stdout}")
        if sys.platform == "linux" and "not found" in result.stdout:
            sys.exit(f"Missing dependency in {library}:\n{result.stdout}")

if len(sys.argv) == 1:
    # Require normal interpreter teardown, including native objects held in
    # module globals. A successful assertion run alone cannot detect exit crashes.
    for case in ("import", "mesh", "regrid"):
        command = [sys.executable, "-X", "faulthandler", __file__, case]
        print(f"Checking interpreter shutdown: {case}", flush=True)
        completed = subprocess.run(command, check=False)
        if completed.returncode:
            if shutil.which("gdb"):
                subprocess.run(
                    ["gdb", "--batch", "-ex", "run", "-ex", "thread apply all bt", "--args", *command],
                    check=False,
                )
            sys.exit(f"{case} process failed with exit code {completed.returncode}")
    print("Installed AXIS native wheel passed smoke tests and interpreter shutdown", flush=True)
    sys.exit(0)

assert "site-packages" in str(Path(axis.__file__).resolve()), axis.__file__
if sys.argv[1] == "import":
    sys.exit(0)
mesh = axis.make_regular_mesh(4, 4, 0.0, 0.0, 1.0, 1.0)
assert mesh is not None
if sys.argv[1] == "mesh":
    sys.exit(0)
source = xr.Dataset(coords={"lat": [-30.0, 0.0, 30.0], "lon": [0.0, 30.0, 60.0]})
target = xr.Dataset(coords={"lat": [-15.0, 15.0], "lon": [15.0, 45.0]})
field = xr.DataArray(np.ones((3, 3)), dims=("lat", "lon"), coords=source.coords)
regridder = axis.Regridder(source, target, method="nearest")
try:
    result = regridder(field)
    assert result.shape == (2, 2), result.shape
    np.testing.assert_allclose(result.values, 1.0)
finally:
    regridder.close()
assert importlib.metadata.version("axis-regrid")
subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
subprocess.run(["axis-regrid", "--help"], check=True)
print("Installed AXIS native wheel passed smoke tests")
