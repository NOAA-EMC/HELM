// test_static_driver_registration.cpp
//
// Built only for a static libamio (AMIO_LIBRARY_TYPE=STATIC).  The executable
// links AMIO::amio_core and nothing else of AMIO: no driver archive is named
// and no `--whole-archive` is used.  The three backend drivers must still be
// registered, which holds only if backend_factory.cpp references their
// registration symbols strongly (AMIO_DRIVERS_IN_STATIC_LIBRARY) so the linker
// extracts the driver translation units from their archives.
//
// A shared libamio hides BackendFactory, so this test cannot link against it;
// there the same property is covered by the `--whole-archive` link of
// libamio.so and by unit.e2e_netcdf_roundtrip.

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include "factory/backend_factory.hpp"

int main() {
    const std::vector<std::string> keys = amio::detail::BackendFactory::instance().registered_keys();
    int missing = 0;
    for (const char *expected : {"netcdf4", "zarr3", "grib2"}) {
        if (std::find(keys.begin(), keys.end(), expected) == keys.end()) {
            std::fprintf(stderr, "FAIL: backend '%s' is not registered\n", expected);
            ++missing;
        }
    }
    std::printf("registered backends:");
    for (const std::string &key : keys) {
        std::printf(" %s", key.c_str());
    }
    std::printf("\n");
    return missing == 0 ? 0 : 1;
}
