#include <amio/amio.h>
#include <mpi.h>
#include <netcdf.h>
#include <unistd.h>

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

int main(int argc, char **argv) {
    int provided = 0;
    assert(MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided) == MPI_SUCCESS);
    assert(provided == MPI_THREAD_MULTIPLE);
    const std::string path = "/tmp/amio-metadata-" + std::to_string(getpid()) + ".nc";
    const std::string manifest =
        "backend: netcdf4\npath: " + path +
        "\ndata_model: enhanced\nworker_pool: {threads: 2}\n"
        "staging_pool: {buffer_count: 4, buffer_capacity_bytes: 4096}\n"
        "codec: {active_codec: blosc, lossless_allow_list: [blosc]}\n"
        "unlimited_dimensions: [time]\nvariable_dimensions: {crs: [], fire: [time, x]}\n"
        "global_attributes:\n"
        "  provenance: {type: text, value: '0012'}\n"
        "  version: {type: i32, value: 4}\n"
        "  large_integer: 9223372036854775807\n"
        "  sources: {type: string, values: ['first', 'second']}\n"
        "variables:\n"
        "  crs:\n"
        "    attributes: {grid_mapping_name: latitude_longitude}\n"
        "  fire:\n"
        "    attributes:\n"
        "      _FillValue: {type: f32, value: -9999}\n"
        "      flag_values: {type: i8, values: [-1, 0, 1]}\n";
    amio_core_handle core = nullptr;
    amio_dataset_handle dataset = nullptr;
    assert(amio_init_from_string(manifest.c_str(), "yaml", &core) == AMIO_OK);
    assert(amio_open_dataset_from_string(core, manifest.c_str(), "yaml", AMIO_MODE_WRITE, &dataset) == AMIO_OK);
    size_t rank = 0;
    assert(amio_get_variable_rank(dataset, "fire", &rank) == AMIO_ERR_INVALID_INPUT);

    amio_write_variable_t schema[2]{};
    schema[0].struct_size = sizeof(schema[0]);
    schema[0].version = AMIO_WRITE_VARIABLE_VERSION;
    schema[0].name = "crs";
    schema[0].dtype = AMIO_DTYPE_I32;
    schema[1].struct_size = sizeof(schema[1]);
    schema[1].version = AMIO_WRITE_VARIABLE_VERSION;
    schema[1].name = "fire";
    schema[1].dtype = AMIO_DTYPE_F32;
    schema[1].rank = 2;
    schema[1].global_extents[0] = 2;
    schema[1].global_extents[1] = 3;
    assert(amio_prepare_write_schema(dataset, schema, 2) == AMIO_OK);

    amio_shape_t scalar{};
    const std::int32_t crs = 42;
    amio_io_handle io = nullptr;
    amio_shape_t invalid_scalar{};
    invalid_scalar.extents[0] = 1;
    assert(amio_write(dataset, "crs", &crs, AMIO_DTYPE_I32, &invalid_scalar, &io) == AMIO_ERR_INVALID_INPUT);
    amio_write_region_t scalar_region{};
    assert(amio_write_region(dataset, "crs", &crs, AMIO_DTYPE_I32, &scalar, &scalar_region, &io) == AMIO_ERR_INVALID_INPUT);
    const amio_region_write_t scalar_batch{"crs", &crs, AMIO_DTYPE_I32, &scalar, &scalar_region};
    assert(amio_write_region_batch(dataset, &scalar_batch, 1, &io) == AMIO_ERR_INVALID_INPUT);
    assert(amio_write(dataset, "crs", &crs, AMIO_DTYPE_I32, &scalar, &io) == AMIO_OK);
    assert(amio_wait(io, 30000) == AMIO_OK);
    const float values[6] = {1, 2, 3, 4, 5, 6};
    amio_shape_t shape{};
    shape.rank = 2;
    shape.extents[0] = 2;
    shape.extents[1] = 3;
    assert(amio_write(dataset, "fire", values, AMIO_DTYPE_F32, &shape, &io) == AMIO_OK);
    assert(amio_wait(io, 30000) == AMIO_OK);
    assert(amio_close_dataset(dataset) == AMIO_OK);

    int ncid = -1;
    int varid = -1;
    assert(nc_open(path.c_str(), NC_NOWRITE, &ncid) == NC_NOERR);
    assert(nc_inq_varid(ncid, "fire", &varid) == NC_NOERR);
    nc_type type = NC_NAT;
    size_t count = 0;
    signed char flags[3]{};
    assert(nc_inq_att(ncid, varid, "flag_values", &type, &count) == NC_NOERR && type == NC_BYTE && count == 3);
    assert(nc_get_att_schar(ncid, varid, "flag_values", flags) == NC_NOERR && flags[0] == -1 && flags[1] == 0 && flags[2] == 1);
    assert(nc_inq_att(ncid, NC_GLOBAL, "version", &type, &count) == NC_NOERR && type == NC_INT && count == 1);
    int version = 0;
    assert(nc_get_att_int(ncid, NC_GLOBAL, "version", &version) == NC_NOERR && version == 4);
    long long large_integer = 0;
    assert(nc_get_att_longlong(ncid, NC_GLOBAL, "large_integer", &large_integer) == NC_NOERR && large_integer == INT64_MAX);
    assert(nc_inq_att(ncid, NC_GLOBAL, "provenance", &type, &count) == NC_NOERR && type == NC_CHAR && count == 4);
    char provenance[4]{};
    assert(nc_get_att_text(ncid, NC_GLOBAL, "provenance", provenance) == NC_NOERR && std::memcmp(provenance, "0012", 4) == 0);
    char *sources[2]{};
    assert(nc_inq_att(ncid, NC_GLOBAL, "sources", &type, &count) == NC_NOERR && type == NC_STRING && count == 2);
    assert(nc_get_att_string(ncid, NC_GLOBAL, "sources", sources) == NC_NOERR);
    assert(std::strcmp(sources[0], "first") == 0 && std::strcmp(sources[1], "second") == 0);
    assert(nc_free_string(2, sources) == NC_NOERR);
    assert(nc_close(ncid) == NC_NOERR);

    assert(amio_open_dataset_from_string(core, manifest.c_str(), "yaml", AMIO_MODE_READ, &dataset) == AMIO_OK);
    assert(amio_get_variable_rank(dataset, "fire", &rank) == AMIO_OK && rank == 2);
    assert(amio_get_variable_rank(dataset, "crs", &rank) == AMIO_OK && rank == 0);
    assert(amio_get_variable_rank(dataset, "missing", &rank) == AMIO_ERR_BACKEND_FAILURE);
    std::int64_t length = 0;
    assert(amio_get_dimension_length(dataset, "time", &length) == AMIO_OK && length == 2);
    assert(amio_get_dimension_length(dataset, "missing", &length) == AMIO_ERR_BACKEND_FAILURE);
    char name[16] = {};
    size_t name_length = 0;
    assert(amio_get_variable_dimension(dataset, "fire", 0, nullptr, 0, &name_length, &length) == AMIO_OK);
    assert(name_length == 4 && length == 2);
    assert(amio_get_variable_dimension(dataset, "fire", 0, name, 4, &name_length, &length) == AMIO_ERR_BUFFER_TOO_SMALL);
    assert(amio_get_variable_dimension(dataset, "fire", 0, name, sizeof(name), &name_length, &length) == AMIO_OK);
    assert(std::strcmp(name, "time") == 0);
    assert(amio_get_variable_dimension(dataset, "fire", 1, name, sizeof(name), &name_length, &length) == AMIO_OK);
    assert(std::strcmp(name, "x") == 0 && length == 3);
    assert(amio_get_variable_dimension(dataset, "fire", 2, name, sizeof(name), &name_length, &length) == AMIO_ERR_INVALID_INPUT);
    assert(amio_get_variable_dimension(dataset, "crs", 0, name, sizeof(name), &name_length, &length) == AMIO_ERR_INVALID_INPUT);
    amio_stored_attribute_type_t attr_type = AMIO_ATTR_TEXT;
    assert(amio_get_attribute_info(dataset, "fire", "flag_values", &attr_type, &count) == AMIO_OK && attr_type == AMIO_ATTR_I8 && count == 3);
    assert(amio_get_attribute_info(dataset, "fire", "_FillValue", &attr_type, &count) == AMIO_OK && attr_type == AMIO_ATTR_F32 && count == 1);
    assert(amio_get_attribute_info(dataset, nullptr, "provenance", &attr_type, &count) == AMIO_OK && attr_type == AMIO_ATTR_TEXT && count == 4);
    assert(amio_get_attribute_info(dataset, nullptr, "sources", &attr_type, &count) == AMIO_OK && attr_type == AMIO_ATTR_STRING && count == 2);
    assert(amio_get_attribute_info(dataset, nullptr, "missing", &attr_type, &count) == AMIO_ERR_BACKEND_FAILURE);
    int64_t timesteps = 0;
    assert(amio_describe(dataset, "fire", &shape, &timesteps) == AMIO_OK && shape.rank == 1 && timesteps == 2);
    assert(amio_describe(dataset, "crs", &shape, &timesteps) == AMIO_OK && shape.rank == 0 && timesteps == 1);
    amio_view_handle view = nullptr;
    amio_bbox_t scalar_bbox{};
    assert(amio_read(dataset, "crs", 0, &scalar_bbox, &view) == AMIO_ERR_INVALID_INPUT);
    assert(amio_read(dataset, "crs", 0, nullptr, &view) == AMIO_OK);
    const void *data = nullptr;
    size_t bytes = 0;
    assert(amio_view_data(view, &data, &bytes) == AMIO_OK && bytes == sizeof(crs));
    assert(std::memcmp(data, &crs, bytes) == 0);
    assert(amio_release_view(view) == AMIO_OK);
    assert(amio_read(dataset, "fire", 1, nullptr, &view) == AMIO_OK);
    assert(amio_view_data(view, &data, &bytes) == AMIO_OK && bytes == 3 * sizeof(float));
    assert(std::memcmp(data, values + 3, bytes) == 0);
    assert(amio_release_view(view) == AMIO_OK);
    assert(amio_close_dataset(dataset) == AMIO_OK);

    // Rename an ordinary vector after enddef: NetCDF otherwise refuses to
    // create an invalid multi-element _FillValue directly.
    const std::string bad_path = path + ".bad";
    assert(nc_create(bad_path.c_str(), NC_CLOBBER, &ncid) == NC_NOERR);
    int dimid = -1;
    assert(nc_def_dim(ncid, "x", 3, &dimid) == NC_NOERR);
    assert(nc_def_var(ncid, "bad", NC_FLOAT, 1, &dimid, &varid) == NC_NOERR);
    int bad_type_varid = -1;
    assert(nc_def_var(ncid, "bad_type", NC_FLOAT, 1, &dimid, &bad_type_varid) == NC_NOERR);
    const float malformed_fill[2] = {-1, -2};
    assert(nc_put_att_float(ncid, varid, "malformed_fill_value", NC_FLOAT, 2, malformed_fill) == NC_NOERR);
    assert(nc_put_att_text(ncid, bad_type_varid, "malformed_fill_value", 1, "x") == NC_NOERR);
    assert(nc_enddef(ncid) == NC_NOERR);
    assert(nc_rename_att(ncid, varid, "malformed_fill_value", "_FillValue") == NC_NOERR);
    assert(nc_rename_att(ncid, bad_type_varid, "malformed_fill_value", "_FillValue") == NC_NOERR);
    assert(nc_close(ncid) == NC_NOERR);
    const std::string bad_manifest = "backend: netcdf4\npath: " + bad_path + "\n";
    assert(amio_open_dataset_from_string(core, bad_manifest.c_str(), "yaml", AMIO_MODE_READ, &dataset) == AMIO_OK);
    assert(amio_get_attribute_info(dataset, "bad", "_FillValue", &attr_type, &count) == AMIO_OK);
    assert(attr_type == AMIO_ATTR_F32 && count == 2);
    assert(amio_get_attribute_info(dataset, "bad_type", "_FillValue", &attr_type, &count) == AMIO_OK);
    assert(attr_type == AMIO_ATTR_TEXT && count == 1);
    double first = 0;
    assert(amio_get_var_attribute_double(dataset, "bad", "_FillValue", &first) == AMIO_OK && first == -1);
    assert(amio_close_dataset(dataset) == AMIO_OK);

    const std::string bad_write_path = path + ".bad-write";
    const std::string bad_write_manifest = "backend: netcdf4\npath: " + bad_write_path +
                                           "\ndata_model: classic\nglobal_attributes: {version: {type: u64, value: 1}}\n";
    dataset = nullptr;
    assert(amio_open_dataset_from_string(core, bad_write_manifest.c_str(), "yaml", AMIO_MODE_WRITE, &dataset) == AMIO_ERR_BACKEND_FAILURE);
    assert(dataset == nullptr);
    assert(nc_open(bad_write_path.c_str(), NC_NOWRITE, &ncid) != NC_NOERR);

    const std::string bad_fill_path = path + ".bad-fill-write";
    const std::string bad_fill_manifest = "backend: netcdf4\npath: " + bad_fill_path +
                                          "\ndata_model: enhanced\nvariables: {bad: {attributes: "
                                          "{_FillValue: {type: f32, values: [-1, -2]}}}}\n";
    assert(amio_open_dataset_from_string(core, bad_fill_manifest.c_str(), "yaml", AMIO_MODE_WRITE, &dataset) == AMIO_OK);
    amio_write_variable_t bad_schema{};
    bad_schema.struct_size = sizeof(bad_schema);
    bad_schema.version = AMIO_WRITE_VARIABLE_VERSION;
    bad_schema.name = "bad";
    bad_schema.dtype = AMIO_DTYPE_F32;
    bad_schema.rank = 1;
    bad_schema.global_extents[0] = 3;
    assert(amio_prepare_write_schema(dataset, &bad_schema, 1) == AMIO_ERR_BACKEND_FAILURE);
    assert(amio_close_dataset(dataset) == AMIO_OK);
    assert(amio_finalize(core) == AMIO_OK);
    assert(std::remove(bad_fill_path.c_str()) == 0);
    assert(std::remove(bad_path.c_str()) == 0);
    assert(std::remove(path.c_str()) == 0);
    assert(MPI_Finalize() == MPI_SUCCESS);
}
