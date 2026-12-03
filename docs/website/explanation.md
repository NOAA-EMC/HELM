# Explanation

## How the libraries fit together

HELM separates capabilities into libraries that applications can combine.
AXIS handles spatial interpolation, HALO handles communication, and TICK
handles time. SPAN provides array views and shared-memory interfaces; DAGR
provides graph routing. AMIO handles I/O, LOGS operational status, CONF
configuration, and BLEND array blending. Consult each library's guide for its
actual dependencies and supported interfaces.

The [project charter](https://github.com/NOAA-EMC/HELM/blob/develop/docs/architecture/project_charter.md)
describes the architectural goals and intended relationships. It is a vision
document; the implementation and tests determine what is available today.
