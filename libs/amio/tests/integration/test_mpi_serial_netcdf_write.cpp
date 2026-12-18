#include <amio/amio.h>
#include <mpi.h>
#include <netcdf.h>

#include <cstdio>
#include <filesystem>
#include <string>

namespace {
void check(bool condition, const char *message) {
    if (!condition) {
        std::fprintf(stderr, "%s\n", message);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
}  // namespace

int main(int argc, char **argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_SINGLE, &provided);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    const auto path = (std::filesystem::current_path() / "serial-rank-local-write.nc").string();
    if (rank == 0) {
        const std::string manifest = "backend: netcdf4\npath: " + path +
                                     "\nserial_io: true\ndata_model: enhanced\nworker_pool: {threads: 0}\n"
                                     "staging_pool: {buffer_count: 1, max_buffer_count: 1, buffer_capacity_bytes: 4096}\n"
                                     "variable_dimensions: {fire: [y, x]}\n";
        amio_core_handle core = nullptr;
        amio_dataset_handle dataset = nullptr;
        check(amio_init_from_string(manifest.c_str(), "yaml", &core) == AMIO_OK, "serial init");
        check(amio_open_dataset_from_string(core, manifest.c_str(), "yaml", AMIO_MODE_WRITE, &dataset) == AMIO_OK, "serial open");
        amio_write_variable_t variable{};
        variable.struct_size = sizeof(variable);
        variable.version = AMIO_WRITE_VARIABLE_VERSION;
        variable.name = "fire";
        variable.dtype = AMIO_DTYPE_F64;
        variable.rank = 2;
        variable.global_extents[0] = 2;
        variable.global_extents[1] = 3;
        check(amio_prepare_write_schema(dataset, &variable, 1) == AMIO_OK, "serial schema");
        const double values[] = {1, 2, 3, 4, 5, 6};
        amio_shape_t shape{};
        shape.rank = 2;
        shape.extents[0] = 2;
        shape.extents[1] = 3;
        amio_write_region_t region{};
        region.rank = 2;
        region.global_extents[0] = 2;
        region.global_extents[1] = 3;
        amio_region_write_t write{"fire", values, AMIO_DTYPE_F64, &shape, &region};
        amio_io_handle io = nullptr;
        check(amio_write_region_batch(dataset, &write, 1, &io) == AMIO_OK, "serial batch");
        check(amio_wait(io, 0) == AMIO_OK, "serial wait");
        check(amio_close_dataset(dataset) == AMIO_OK, "serial close");
        check(amio_finalize(core) == AMIO_OK, "serial finalize");

        int file = -1, var = -1;
        check(nc_open(path.c_str(), NC_NOWRITE, &file) == NC_NOERR, "open output");
        check(nc_inq_varid(file, "fire", &var) == NC_NOERR, "find output");
        double actual[6]{};
        check(nc_get_var_double(file, var, actual) == NC_NOERR, "read output");
        for (int i = 0; i < 6; ++i) check(actual[i] == values[i], "output values");
        check(nc_close(file) == NC_NOERR, "close output");
        std::filesystem::remove(path);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
}
