# Build and maintain the documentation

Install Python 3.11 or newer with development headers, CMake 3.21 or newer,
a C++20 compiler, MPI development headers and libraries, Doxygen, and
doxybook2 1.5.0. AXIS also needs Kokkos, KokkosKernels, and ArborX; its CMake
configuration fetches them if they are not installed, which requires network
access. From the repository root:

```sh
python -m venv .venv-docs
. .venv-docs/bin/activate
python -m pip install -r requirements-docs.txt
cmake -S libs/axis -B .docs-build/native-axis \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DKokkos_ENABLE_OPENMP=OFF -DKokkos_ENABLE_SERIAL=ON \
  -DAXIS_BUILD_PYTHON=ON -DAXIS_ENABLE_NETCDF=OFF -DAXIS_ENABLE_PROJ=OFF \
  -DHALO_BUILD_FORTRAN=OFF \
  -DPython_EXECUTABLE="$(python -c 'import sys; print(sys.executable)')" \
  -Dnanobind_DIR="$(python -m nanobind --cmake_dir)"
cmake --build .docs-build/native-axis --target axis_py_stub --parallel 2
AXIS_PYTHON_STUB="$PWD/.docs-build/native-axis/python/axis_py.pyi" python scripts/build_docs.py
```

Alternatively, install AXIS in the active Python environment and the builder
uses its installed `axis/axis_py.pyi`. Rebuild the stub when changing the native
bindings. The documentation configuration disables optional PROJ and NetCDF
support; those features depend on the AXIS build used by your application.

Open `site/index.html` through a local HTTP server, for example
`python -m http.server --directory site`. Rebuild after source changes.
The build writes generated files to `site/` and `.docs-build/`; neither is
source material. The native API uses Doxygen XML converted to Markdown by doxybook2 and rendered
by Zensical. Install the [doxybook2 1.5.0 release](https://github.com/matusnovak/doxybook2/releases/tag/v1.5.0) for your platform and make `doxybook2` available on `PATH`. Python API pages use Zensical's mkdocstrings compatibility support and the generated AXIS stub.

Write tutorials for learning, how-to guides for tasks, reference for facts,
and explanation for context. Check examples and claims against the relevant
library's implementation and tests. The existing library READMEs remain the
source of their detailed instructions.

## Publishing

The documentation workflow builds and tests the site for pull requests. After a
successful build on `develop`, it uploads `site/` and deploys it to GitHub
Pages; a manual run on `develop` can also deploy. In the repository's **Settings
→ Pages**, set the build and deployment source to **GitHub Actions**. Deployment
uses the `github-pages` environment and may require approval if that environment
has protection rules.

For a pull request, download the `documentation-site` artifact from the
workflow run, extract it, and serve its contents locally with
`python -m http.server --directory PATH_TO_EXTRACTED_SITE`. The artifact expires
after seven days; it is not a hosted preview.
