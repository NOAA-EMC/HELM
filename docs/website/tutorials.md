# Tutorials

## Build and test your first HELM library

This walkthrough builds TICK in the HELM development container. You need Git,
Docker, and Docker Compose. Building the image downloads its dependencies.
From the repository root:

```sh
docker compose up -d --build
docker compose exec helm-dev bash
```

In the container, configure and build TICK, then run its tests:

```sh
cd /workspace/helm-project/libs/tick
cmake -S . -B build -DTICK_BUILD_TESTING=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

A successful test run ends with a summary showing no failed tests. Exit the
container shell with `exit`; when finished with the container, run
`docker compose down` from the repository root. Explore TICK's types and
calendars in its [library guide](https://github.com/NOAA-EMC/HELM/blob/develop/libs/tick/README.md).

For an AXIS Python walkthrough, including installation and regridding examples,
see the [AXIS guide](https://github.com/NOAA-EMC/HELM/blob/develop/libs/axis/README.md#python-installation-with-pip-or-uv).
