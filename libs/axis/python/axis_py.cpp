// SPDX-License-Identifier: Apache-2.0
/// @file axis_py.cpp
/// @brief nanobind bindings exposing the AXIS interpolation engine to Python.
///
/// Uses numpy arrays as the zero-copy buffer interface.
///
/// Bindings cover:
///   - Mesh construction (regular lat-lon, named grids, from_descriptor)
///   - Weight generation with full RegridConfig dictionary
///   - Single-field apply and multi-field batch_apply
///   - Weight cache serialize/deserialize (to_bytes / from_bytes)
///   - Conservation check
///
/// Links only against AXIS + nanobind — no AMIO/HALO dependency.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <axis/detail/gnomonic_projector.hpp>
#include <axis/detail/local_weight_block.hpp>
#include <axis/detail/regular_grid_detector.hpp>
#include <axis/detail/spherical_clipper.hpp>
#include <axis/detail/spherical_geometry.hpp>
#include <axis/ingest/grid_descriptor.hpp>
#include <axis/solver/apply.hpp>
#include <axis/solver/conservation.hpp>
#include <axis/solver/gradient_reconstructor.hpp>
#include <axis/solver/interpolation_matrix.hpp>
#include <axis/solver/regrid_config.hpp>
#include <axis/solver/vector_regridder.hpp>
#include <axis/solver/vertical_regridder.hpp>
#include <axis/solver/weight_cache.hpp>
#include <axis/solver/weight_generator.hpp>
#include <axis/topology/gmsh_writer.hpp>
#include <axis/topology/mesh_factory.hpp>
#include <axis/topology/multi_face_grid.hpp>
#include <axis/topology/named_grid_registry.hpp>
#include <axis/topology/projection_builder.hpp>
#include <axis/topology/reduced_gaussian_grid.hpp>
#include <axis/topology/rule_generator.hpp>
#include <axis/topology/structured_grid.hpp>
#include <axis/topology/unstructured_mesh.hpp>
#include <axis/types.hpp>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <numbers>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef AXIS_HAVE_NETCDF
#include <axis/io/esmf_weight_io.hpp>
#endif

#include "../src/distributed/search_geometry.hpp"

namespace nb = nanobind;
using namespace nb::literals;

using HostMesh = axis::topology::UnstructuredMesh<Kokkos::HostSpace>;
using HostMatrix = axis::solver::InterpolationMatrix<Kokkos::HostSpace>;

// ─── Kokkos lifecycle ────────────────────────────────────────────────────────

// Own the Kokkos runtime only when AXIS is the code that initializes it.
static std::mutex kokkos_lifecycle_mutex;

void finalize_owned_kokkos() {
    if (Kokkos::is_initialized()) {
        Kokkos::finalize();
    }
}

void ensure_kokkos() {
    std::lock_guard<std::mutex> lock(kokkos_lifecycle_mutex);
    if (!Kokkos::is_initialized()) {
        Kokkos::initialize();
        // Register after initialize: Kokkos' OpenMP internals may register
        // their own process-exit destructors during initialization, and the
        // atexit stack runs in reverse order. Finalize before those destructors.
        if (std::atexit(finalize_owned_kokkos) != 0) {
            Kokkos::finalize();
            throw std::runtime_error("AXIS could not register Kokkos shutdown cleanup.");
        }
    }
}

namespace axis::python_exec {

template <typename T>
void require_aligned(const T *data) {
    if (reinterpret_cast<std::uintptr_t>(data) % alignof(T) != 0) throw std::invalid_argument("array data must be aligned for its dtype");
}

}  // namespace axis::python_exec

// ─── Helper: Build a regular lat-lon mesh from numpy arrays ──────────────────

HostMesh make_regular_mesh(std::size_t ni, std::size_t nj, double lon_start, double lat_start, double dlon, double dlat) {
    ensure_kokkos();

    nb::gil_scoped_release release;
    const std::size_t n_centers = ni * nj;
    const std::size_t n_corners = (ni + 1) * (nj + 1);

    Kokkos::View<double *, Kokkos::HostSpace> cx("cx", n_centers);
    Kokkos::View<double *, Kokkos::HostSpace> cy("cy", n_centers);
    Kokkos::View<double *, Kokkos::HostSpace> crx("crx", n_corners);
    Kokkos::View<double *, Kokkos::HostSpace> cry("cry", n_corners);

    for (std::size_t j = 0; j < nj; ++j) {
        for (std::size_t i = 0; i < ni; ++i) {
            cx(i + j * ni) = lon_start + (static_cast<double>(i) + 0.5) * dlon;
            cy(i + j * ni) = lat_start + (static_cast<double>(j) + 0.5) * dlat;
        }
    }
    for (std::size_t j = 0; j <= nj; ++j) {
        for (std::size_t i = 0; i <= ni; ++i) {
            crx(i + j * (ni + 1)) = lon_start + static_cast<double>(i) * dlon;
            cry(i + j * (ni + 1)) = lat_start + static_cast<double>(j) * dlat;
        }
    }

    axis::topology::StructuredGrid<Kokkos::HostSpace> grid(ni, nj, std::move(cx), std::move(cy), axis::topology::CoordinateSystem::SphericalDeg);
    grid.set_corners(std::move(crx), std::move(cry));

    return grid.to_unstructured();
}

// ─── Helper: Build a projected mesh (e.g. Lambert Conformal) via PROJ ───────

HostMesh make_projected_mesh(std::size_t ni, std::size_t nj, const std::string &proj_string,
                             nb::ndarray<nb::numpy, const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> center_x,
                             nb::ndarray<nb::numpy, const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> center_y) {
    ensure_kokkos();

    axis::python_exec::require_aligned(center_x.data());
    axis::python_exec::require_aligned(center_y.data());

    axis::ingest::ProjectedParams params;
    params.proj_string = proj_string;

    axis::ingest::BufferViews buffers;
    buffers.ni = ni;
    buffers.nj = nj;
    buffers.center_x = axis::field_view<const double, 1>(center_x.data(), center_x.shape(0));
    buffers.center_y = axis::field_view<const double, 1>(center_y.data(), center_y.shape(0));

    nb::gil_scoped_release release;
    auto grid = axis::topology::ProjectionBuilder::build<Kokkos::HostSpace>(params, buffers);
    return grid.to_unstructured();
}

// ─── Helper: Build an unstructured UGRID mesh from arrays ───────────────────

HostMesh make_ugrid_mesh(nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::device::cpu> node_coords,
                         nb::ndarray<nb::numpy, axis::index_t, nb::ndim<1>, nb::device::cpu> conn_offsets,
                         nb::ndarray<nb::numpy, axis::index_t, nb::ndim<1>, nb::device::cpu> conn_indices, nb::object cell_mask = nb::none(),
                         axis::topology::CoordinateSystem coordinate_system = axis::topology::CoordinateSystem::SphericalDeg,
                         axis::topology::BoundaryModel boundary_model = axis::topology::BoundaryModel::Unspecified) {
    ensure_kokkos();

    axis::ingest::GridDescriptor desc;
    desc.kind = axis::ingest::ConventionKind::UGRID;
    desc.ugrid.topology_dimension = 2;
    desc.ugrid.start_index = 0;
    desc.coord_system = static_cast<axis::ingest::CoordinateSystem>(coordinate_system);

    // The mesh stores coordinates in LayoutLeft. Copy by NumPy strides so both
    // ordinary row-major arrays and Fortran arrays have the same interpretation.
    Kokkos::View<double **, Kokkos::LayoutLeft, Kokkos::HostSpace> packed_coords("python_ugrid_coordinates", node_coords.shape(0),
                                                                                 node_coords.shape(1));
    for (std::size_t i = 0; i < node_coords.shape(0); ++i)
        for (std::size_t d = 0; d < node_coords.shape(1); ++d) packed_coords(i, d) = node_coords(i, d);
    std::vector<axis::index_t> packed_offsets(conn_offsets.shape(0)), packed_indices(conn_indices.shape(0));
    for (std::size_t i = 0; i < packed_offsets.size(); ++i) packed_offsets[i] = conn_offsets(i);
    for (std::size_t i = 0; i < packed_indices.size(); ++i) packed_indices[i] = conn_indices(i);
    desc.buffers.node_coords = axis::field_view<const double, 2>(packed_coords.data(), node_coords.shape(0), node_coords.shape(1));
    desc.buffers.conn_offsets = axis::field_view<const axis::index_t, 1>(packed_offsets.data(), packed_offsets.size());
    desc.buffers.conn_indices = axis::field_view<const axis::index_t, 1>(packed_indices.data(), packed_indices.size());
    std::vector<int> packed_mask;
    if (!cell_mask.is_none()) {
        auto mask = nb::cast<nb::ndarray<const int, nb::ndim<1>, nb::device::cpu>>(cell_mask);
        packed_mask.resize(mask.shape(0));
        for (std::size_t i = 0; i < packed_mask.size(); ++i) packed_mask[i] = mask(i);
        desc.buffers.cell_mask = axis::field_view<const int, 1>(packed_mask.data(), packed_mask.size());
    }

    // UGRID's descriptor validator requires nonempty source buffers, while an
    // empty MPI rank is a valid AXIS mesh partition. Preserve that case without
    // inventing an owned cell on the rank.
    if (packed_offsets.size() == 1 && packed_offsets[0] == 0 && packed_indices.empty()) {
        if (!packed_mask.empty()) throw std::invalid_argument("make_ugrid_mesh: empty mesh must have an empty cell_mask");
        Kokkos::View<axis::index_t *, Kokkos::HostSpace> offsets("python_empty_mesh_offsets", 1);
        offsets(0) = 0;
        Kokkos::View<axis::index_t *, Kokkos::HostSpace> indices("python_empty_mesh_indices", 0);
        axis::topology::GeometryMetadata geometry;
        geometry.boundary_model = boundary_model;
        return HostMesh(std::move(packed_coords), std::move(offsets), std::move(indices), coordinate_system, {}, {}, geometry);
    }

    nb::gil_scoped_release release;
    auto mesh = axis::topology::MeshFactory::from_descriptor<Kokkos::HostSpace>(desc);
    auto geometry = mesh.geometry_metadata();
    geometry.boundary_model = boundary_model;
    mesh.set_geometry_metadata(geometry);
    return mesh;
}

HostMesh make_reduced_gaussian_mesh(nb::ndarray<const double, nb::ndim<1>, nb::device::cpu> latitude_bounds, nb::list longitude_bounds_by_row,
                                    bool periodic, double period, bool increasing, bool conforming) {
    ensure_kokkos();
    std::vector<double> latitudes(latitude_bounds.shape(0));
    for (std::size_t j = 0; j < latitude_bounds.shape(0); ++j) latitudes[j] = latitude_bounds(j);
    std::vector<axis::topology::ReducedGaussianRow> rows;
    rows.reserve(nb::len(longitude_bounds_by_row));
    for (nb::handle item : longitude_bounds_by_row) {
        auto bounds = nb::cast<nb::ndarray<const double, nb::ndim<1>, nb::device::cpu>>(item);
        std::vector<double> row(bounds.shape(0));
        for (std::size_t i = 0; i < bounds.shape(0); ++i) row[i] = bounds(i);
        rows.push_back({std::move(row)});
    }
    axis::topology::ReducedGaussianGrid grid(std::move(latitudes), std::move(rows), axis::topology::CoordinateSystem::SphericalDeg,
                                             axis::topology::LongitudePeriodicity{periodic, period, increasing});
    nb::gil_scoped_release release;
    return grid.to_unstructured<Kokkos::HostSpace>(conforming);
}

axis::topology::FaceEdge parse_face_edge(const std::string &edge) {
    if (edge == "south" || edge == "South") return axis::topology::FaceEdge::South;
    if (edge == "east" || edge == "East") return axis::topology::FaceEdge::East;
    if (edge == "north" || edge == "North") return axis::topology::FaceEdge::North;
    if (edge == "west" || edge == "West") return axis::topology::FaceEdge::West;
    throw std::invalid_argument("make_multiface_mesh: edge must be south, east, north, or west");
}

HostMesh make_multiface_mesh(nb::list face_specs, nb::list connection_specs, axis::topology::CoordinateSystem coordinate_system,
                             nb::list equivalence_specs) {
    ensure_kokkos();
    using Face = axis::topology::StructuredFace<Kokkos::HostSpace>;
    std::vector<Face> faces;
    faces.reserve(nb::len(face_specs));
    for (nb::handle item : face_specs) {
        nb::dict spec = nb::cast<nb::dict>(item);
        const auto ni = nb::cast<std::size_t>(spec["ni"]);
        const auto nj = nb::cast<std::size_t>(spec["nj"]);
        auto coords = nb::cast<nb::ndarray<const double, nb::ndim<2>, nb::device::cpu>>(spec["node_coords"]);
        if (ni == std::numeric_limits<std::size_t>::max() || nj == std::numeric_limits<std::size_t>::max() ||
            ni + 1 > std::numeric_limits<std::size_t>::max() / (nj + 1)) {
            throw std::overflow_error("make_multiface_mesh: face node count overflows size_t");
        }
        const std::size_t expected_nodes = (ni + 1) * (nj + 1);
        if (coords.shape(0) != expected_nodes || (coords.shape(1) != 2 && coords.shape(1) != 3)) {
            throw std::invalid_argument("make_multiface_mesh: node_coords must have shape ((ni+1)*(nj+1), 2 or 3)");
        }
        Face face;
        face.ni = ni;
        face.nj = nj;
        face.reverse_cell_orientation = spec.contains("reverse_cell_orientation") && nb::cast<bool>(spec["reverse_cell_orientation"]);
        face.node_coords = Kokkos::View<double **, Kokkos::LayoutLeft, Kokkos::HostSpace>("python_face_coords", expected_nodes, coords.shape(1));
        for (std::size_t node = 0; node < expected_nodes; ++node) {
            for (std::size_t d = 0; d < coords.shape(1); ++d) {
                face.node_coords(node, d) = coords(node, d);
            }
        }
        faces.push_back(std::move(face));
    }

    std::vector<axis::topology::FaceConnection> connections;
    connections.reserve(nb::len(connection_specs));
    for (nb::handle item : connection_specs) {
        nb::dict spec = nb::cast<nb::dict>(item);
        connections.push_back({nb::cast<std::size_t>(spec["face_a"]), parse_face_edge(nb::cast<std::string>(spec["edge_a"])),
                               nb::cast<std::size_t>(spec["face_b"]), parse_face_edge(nb::cast<std::string>(spec["edge_b"])),
                               nb::cast<bool>(spec["reversed"])});
    }

    std::vector<std::vector<axis::topology::FaceVertexRef>> equivalences;
    equivalences.reserve(nb::len(equivalence_specs));
    for (nb::handle group_handle : equivalence_specs) {
        std::vector<axis::topology::FaceVertexRef> group;
        for (nb::handle ref_handle : nb::cast<nb::list>(group_handle)) {
            auto ref = nb::cast<nb::tuple>(ref_handle);
            if (nb::len(ref) != 3) throw std::invalid_argument("make_multiface_mesh: vertex references must be (face, i, j) triples");
            group.push_back({nb::cast<std::size_t>(ref[0]), nb::cast<std::size_t>(ref[1]), nb::cast<std::size_t>(ref[2])});
        }
        equivalences.push_back(std::move(group));
    }

    nb::gil_scoped_release release;
    axis::topology::MultiFaceGrid<Kokkos::HostSpace> grid(std::move(faces), std::move(connections), coordinate_system, std::move(equivalences));
    return grid.to_unstructured();
}

// ─── Helper: Parse RegridConfig from Python dict ─────────────────────────────

axis::solver::RegridConfig parse_regrid_config(const nb::dict &config) {
    for (auto [key_obj, value] : config) {
        if (!nb::isinstance<nb::str>(key_obj)) throw std::invalid_argument("RegridConfig dictionary keys must be strings");
        const auto key = nb::cast<std::string>(key_obj);
        if (key != "method" && key != "norm_type" && key != "unmapped" && key != "line_type" && key != "extrap_method" && key != "use_limiter")
            throw std::invalid_argument("Unknown RegridConfig key: '" + key + "'");
    }

    axis::solver::RegridConfig cfg;

    if (config.contains("method")) {
        auto method_obj = config["method"];
        // Accept enum directly or string
        if (nb::isinstance<axis::solver::InterpolationMethod>(method_obj)) {
            cfg.method = nb::cast<axis::solver::InterpolationMethod>(method_obj);
        } else if (nb::isinstance<nb::str>(method_obj)) {
            std::string m = nb::cast<std::string>(method_obj);
            if (m == "bilinear" || m == "Bilinear")
                cfg.method = axis::solver::InterpolationMethod::Bilinear;
            else if (m == "nearest" || m == "nearest_neighbor" || m == "NearestNeighbor")
                cfg.method = axis::solver::InterpolationMethod::NearestNeighbor;
            else if (m == "bicubic" || m == "Bicubic")
                cfg.method = axis::solver::InterpolationMethod::Bicubic;
            else if (m == "patch" || m == "Patch")
                cfg.method = axis::solver::InterpolationMethod::Patch;
            else if (m == "conservative" || m == "Conservative1stOrder")
                cfg.method = axis::solver::InterpolationMethod::Conservative1stOrder;
            else if (m == "conservative2nd" || m == "Conservative2ndOrder")
                cfg.method = axis::solver::InterpolationMethod::Conservative2ndOrder;
            else
                throw std::invalid_argument("Unknown method: " + m);
        } else {
            throw std::invalid_argument("method must be an enum or string");
        }
    }

    if (config.contains("norm_type")) {
        auto nt = config["norm_type"];
        if (nb::isinstance<axis::solver::NormType>(nt)) {
            cfg.norm_type = nb::cast<axis::solver::NormType>(nt);
        } else if (nb::isinstance<nb::str>(nt)) {
            std::string s = nb::cast<std::string>(nt);
            if (s == "dstarea" || s == "DstArea")
                cfg.norm_type = axis::solver::NormType::DstArea;
            else if (s == "fracarea" || s == "FracArea")
                cfg.norm_type = axis::solver::NormType::FracArea;
            else
                throw std::invalid_argument("Unknown norm_type: " + s);
        } else {
            throw std::invalid_argument("norm_type must be an enum or string");
        }
    }

    if (config.contains("unmapped")) {
        auto um = config["unmapped"];
        if (nb::isinstance<axis::solver::UnmappedAction>(um)) {
            cfg.unmapped = nb::cast<axis::solver::UnmappedAction>(um);
        } else if (nb::isinstance<nb::str>(um)) {
            std::string s = nb::cast<std::string>(um);
            if (s == "error" || s == "Error")
                cfg.unmapped = axis::solver::UnmappedAction::Error;
            else if (s == "ignore" || s == "Ignore")
                cfg.unmapped = axis::solver::UnmappedAction::Ignore;
            else
                throw std::invalid_argument("Unknown unmapped action: " + s);
        } else {
            throw std::invalid_argument("unmapped must be an enum or string");
        }
    }

    if (config.contains("line_type")) {
        auto lt = config["line_type"];
        if (nb::isinstance<axis::solver::LineType>(lt)) {
            cfg.line_type = nb::cast<axis::solver::LineType>(lt);
        } else if (nb::isinstance<nb::str>(lt)) {
            std::string s = nb::cast<std::string>(lt);
            if (s == "cartesian" || s == "Cartesian")
                cfg.line_type = axis::solver::LineType::Cartesian;
            else if (s == "great_circle" || s == "GreatCircle")
                cfg.line_type = axis::solver::LineType::GreatCircle;
            else
                throw std::invalid_argument("Unknown line_type: " + s);
        } else {
            throw std::invalid_argument("line_type must be an enum or string");
        }
    }

    if (config.contains("extrap_method")) {
        auto em = config["extrap_method"];
        if (nb::isinstance<nb::str>(em)) {
            std::string s = nb::cast<std::string>(em);
            if (s == "none" || s == "None")
                cfg.extrap_method = axis::solver::ExtrapolationAction::None;
            else if (s == "nearest_wet" || s == "NearestWet")
                cfg.extrap_method = axis::solver::ExtrapolationAction::NearestWet;
            else
                throw std::invalid_argument("Unknown extrap_method: " + s);
        } else {
            throw std::invalid_argument("extrap_method must be a string ('none' or 'nearest_wet')");
        }
    }

    if (config.contains("use_limiter")) {
        cfg.use_limiter = nb::cast<bool>(config["use_limiter"]);
    }

    // Default Conservative2ndOrder to no extrapolation (RegridConfig's default
    // is NearestWet), but never override an explicit user choice — the native
    // generator rejects unsupported combinations instead of silently ignoring them.
    if (cfg.method == axis::solver::InterpolationMethod::Conservative2ndOrder && !config.contains("extrap_method")) {
        cfg.extrap_method = axis::solver::ExtrapolationAction::None;
    }
    return cfg;
}

// ─── Module definition ───────────────────────────────────────────────────────

namespace axis::python_exec {

template <typename T, std::size_t Rank>
using Input = nb::ndarray<nb::numpy, const T, nb::ndim<Rank>, nb::device::cpu>;

template <typename T>
const T *contiguous_ptr_or_pack(Input<T, 1> arr, std::vector<T> &scratch) {
    require_aligned(arr.data());
    const std::size_t n = arr.shape(0);
    if (n <= 1 || arr.stride(0) == 1) return arr.data();
    scratch.resize(n);
    for (std::size_t i = 0; i < n; ++i) scratch[i] = arr(i);
    return scratch.data();
}

inline std::size_t elements(std::size_t rows, std::size_t cols) {
    if (cols && rows > std::numeric_limits<std::size_t>::max() / cols) throw std::invalid_argument("array shape exceeds addressable size");
    return rows * cols;
}

template <typename T>
auto owned_array(std::unique_ptr<T[]> data, std::initializer_list<std::size_t> shape, bool fortran = false) {
    auto *ptr = data.get();
    nb::capsule owner(ptr, [](void *p) noexcept { delete[] static_cast<T *>(p); });
    data.release();
    const std::int64_t strides[] = {1, static_cast<std::int64_t>(*shape.begin())};
    return nb::ndarray<nb::numpy, T>(ptr, shape.size(), shape.begin(), owner, fortran ? strides : nullptr);
}

template <typename T>
auto apply_1d(HostMatrix &matrix, Input<T, 1> src) {
    ensure_kokkos();
    const auto n_src = matrix.n_src();
    const auto n_dst = matrix.n_dst();
    if (src.shape(0) != n_src) throw std::invalid_argument("src size must match matrix.n_src");
    require_aligned(src.data());
    matrix.to_csr();
    auto dst = std::make_unique<T[]>(n_dst);

    {
        nb::gil_scoped_release release;
        const auto apply = [&](const double *x, double *y) {
            solver::apply<Kokkos::HostSpace>(matrix, field_view<const double, 1>(x, n_src), field_view<double, 1>(y, n_dst));
        };
        if constexpr (std::is_same_v<T, double>) {
            std::vector<double> packed;
            apply(contiguous_ptr_or_pack<double>(src, packed), dst.get());
        } else {
            std::vector<double> x(n_src), y(n_dst);
            for (std::size_t i = 0; i < n_src; ++i) x[i] = src(i);
            apply(x.data(), y.data());
            std::copy(y.begin(), y.end(), dst.get());
        }
    }
    return owned_array(std::move(dst), {n_dst});
}

template <typename Layout>
void run_batch(const HostMatrix &matrix, const double *src, double *dst, const Layout &src_layout, const Layout &dst_layout, bool nan_aware,
               double na_thres) {
    using Src = Kokkos::View<const double **, Layout, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
    using Dst = Kokkos::View<double **, Layout, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
    if (nan_aware)
        solver::nan_batch_apply<Kokkos::HostSpace, Layout>(matrix, Src(src, src_layout), Dst(dst, dst_layout), na_thres);
    else
        solver::batch_apply<Kokkos::HostSpace, Layout>(matrix, Src(src, src_layout), Dst(dst, dst_layout));
}

template <typename T>
auto apply_2d(HostMatrix &matrix, Input<T, 2> src, bool nan_aware, double na_thres = 1.0) {
    ensure_kokkos();
    const auto n_src = matrix.n_src();
    const auto n_dst = matrix.n_dst();
    const auto n_vars = src.shape(1);
    if (src.shape(0) != n_src) throw std::invalid_argument("src shape[0] must match matrix.n_src");
    require_aligned(src.data());

    const auto s0 = src.stride(0);
    const auto s1 = src.stride(1);
    const bool left = (n_src <= 1 || s0 == 1) && (n_vars <= 1 || std::cmp_equal(s1, n_src));
    const bool right = (n_src <= 1 || std::cmp_equal(s0, n_vars)) && (n_vars <= 1 || s1 == 1);
    const bool fortran = left || (std::is_same_v<T, float> && !right);
    matrix.to_csr();
    if (nan_aware && matrix.has_linear_reconstruction())
        throw std::invalid_argument("NaN-aware linear reconstruction is not supported; use finite cell averages");
    const auto count = elements(n_dst, n_vars);
    auto dst = std::make_unique<T[]>(count);

    if (n_vars && n_dst) {
        nb::gil_scoped_release release;
        if constexpr (std::is_same_v<T, float>) {
            std::vector<double> x(elements(n_src, n_vars)), y(count);
            if (fortran) {
                for (std::size_t v = 0; v < n_vars; ++v)
                    for (std::size_t i = 0; i < n_src; ++i) x[i + v * n_src] = src(i, v);
                run_batch(matrix, x.data(), y.data(), Kokkos::LayoutLeft(n_src, n_vars), Kokkos::LayoutLeft(n_dst, n_vars), nan_aware, na_thres);
            } else {
                for (std::size_t i = 0; i < n_src; ++i)
                    for (std::size_t v = 0; v < n_vars; ++v) x[i * n_vars + v] = src(i, v);
                run_batch(matrix, x.data(), y.data(), Kokkos::LayoutRight(n_src, n_vars), Kokkos::LayoutRight(n_dst, n_vars), nan_aware, na_thres);
            }
            std::copy(y.begin(), y.end(), dst.get());
        } else if (left) {
            run_batch(matrix, src.data(), dst.get(), Kokkos::LayoutLeft(n_src, n_vars), Kokkos::LayoutLeft(n_dst, n_vars), nan_aware, na_thres);
        } else if (right) {
            run_batch(matrix, src.data(), dst.get(), Kokkos::LayoutRight(n_src, n_vars), Kokkos::LayoutRight(n_dst, n_vars), nan_aware, na_thres);
        } else if (s0 > 0 && s1 > 0) {
            elements(n_src, s0);
            elements(n_vars, s1);
            run_batch(matrix, src.data(), dst.get(), Kokkos::LayoutStride(n_src, s0, n_vars, s1), Kokkos::LayoutStride(n_dst, n_vars, n_vars, 1),
                      nan_aware, na_thres);
        } else {
            // Kokkos layouts use unsigned strides. Pack reversed and broadcast views.
            std::vector<double> packed(elements(n_src, n_vars));
            for (std::size_t i = 0; i < n_src; ++i)
                for (std::size_t v = 0; v < n_vars; ++v) packed[i * n_vars + v] = src(i, v);
            run_batch(matrix, packed.data(), dst.get(), Kokkos::LayoutRight(n_src, n_vars), Kokkos::LayoutRight(n_dst, n_vars), nan_aware, na_thres);
        }
    }
    return owned_array(std::move(dst), {n_dst, n_vars}, fortran);
}

template <typename T>
void bind_apply(nb::module_ &m) {
    m.def("apply_weights", &apply_1d<T>, "matrix"_a, "src"_a);
    m.def("batch_apply", [](HostMatrix &matrix, Input<T, 2> src) { return apply_2d(matrix, src, false); }, "matrix"_a, "src"_a);
    m.def(
        "nan_batch_apply", [](HostMatrix &matrix, Input<T, 2> src, double na_thres) { return apply_2d(matrix, src, true, na_thres); }, "matrix"_a,
        "src"_a, "na_thres"_a);
}

}  // namespace axis::python_exec

#include "point_locator_bindings.hpp"
#include "vertical_conservative_bindings.hpp"

NB_MODULE(axis_py, m) {
    using namespace axis::python_exec;
    m.doc() = "AXIS Python bindings — spatial interpolation for Earth-system fields";

    // ─── Build capability flags ──────────────────────────────────────────────
    // Report which optional AXIS features were compiled in, so Python callers
    // can gate functionality (e.g. projected meshes) without triggering a
    // runtime error deep inside the C++ core.
#ifdef AXIS_ENABLE_PROJ
    m.attr("HAVE_PROJ") = true;
#else
    m.attr("HAVE_PROJ") = false;
#endif
#ifdef AXIS_HAVE_NETCDF
    m.attr("HAVE_NETCDF") = true;
#else
    m.attr("HAVE_NETCDF") = false;
#endif

    // ─── InterpolationMethod enum ────────────────────────────────────────────
    nb::enum_<axis::solver::InterpolationMethod>(m, "Method")
        .value("Bilinear", axis::solver::InterpolationMethod::Bilinear)
        .value("NearestNeighbor", axis::solver::InterpolationMethod::NearestNeighbor)
        .value("Bicubic", axis::solver::InterpolationMethod::Bicubic)
        .value("Patch", axis::solver::InterpolationMethod::Patch)
        .value("Conservative", axis::solver::InterpolationMethod::Conservative1stOrder)
        .value("Conservative1stOrder", axis::solver::InterpolationMethod::Conservative1stOrder)
        .value("Conservative2ndOrder", axis::solver::InterpolationMethod::Conservative2ndOrder);

    // ─── NormType enum ───────────────────────────────────────────────────────
    nb::enum_<axis::solver::NormType>(m, "NormType")
        .value("DstArea", axis::solver::NormType::DstArea)
        .value("FracArea", axis::solver::NormType::FracArea);

    // ─── UnmappedAction enum ─────────────────────────────────────────────────
    nb::enum_<axis::solver::UnmappedAction>(m, "UnmappedAction")
        .value("Error", axis::solver::UnmappedAction::Error)
        .value("Ignore", axis::solver::UnmappedAction::Ignore);

    // ─── LineType enum ───────────────────────────────────────────────────────
    nb::enum_<axis::solver::LineType>(m, "LineType")
        .value("Cartesian", axis::solver::LineType::Cartesian)
        .value("GreatCircle", axis::solver::LineType::GreatCircle);

    nb::enum_<axis::topology::CoordinateSystem>(m, "CoordinateSystem")
        .value("SphericalDeg", axis::topology::CoordinateSystem::SphericalDeg)
        .value("SphericalRad", axis::topology::CoordinateSystem::SphericalRad)
        .value("Cartesian3D", axis::topology::CoordinateSystem::Cartesian3D);

    nb::enum_<axis::topology::BoundaryModel>(m, "BoundaryModel")
        .value("Unspecified", axis::topology::BoundaryModel::Unspecified)
        .value("GreatCircle", axis::topology::BoundaryModel::GreatCircle)
        .value("ConstantLatitude", axis::topology::BoundaryModel::ConstantLatitude)
        .value("CartesianStraight", axis::topology::BoundaryModel::CartesianStraight);

    nb::enum_<axis::topology::CornerPolicy>(m, "CornerPolicy")
        .value("RequireExplicit", axis::topology::CornerPolicy::RequireExplicit)
        .value("GaussianLatLon", axis::topology::CornerPolicy::GaussianLatLon)
        .value("RectilinearMidpoint", axis::topology::CornerPolicy::RectilinearMidpoint)
        .value("CurvilinearApproximate", axis::topology::CornerPolicy::CurvilinearApproximate);

    nb::class_<axis::topology::LongitudePeriodicity>(m, "LongitudePeriodicity")
        .def(nb::init<>())
        .def(nb::init<bool, double, bool>(), "periodic"_a, "period"_a = 360.0, "increasing"_a = true)
        .def_rw("periodic", &axis::topology::LongitudePeriodicity::periodic)
        .def_rw("period", &axis::topology::LongitudePeriodicity::period)
        .def_rw("increasing", &axis::topology::LongitudePeriodicity::increasing);

    // ─── Mesh wrapper class ──────────────────────────────────────────────────
    nb::class_<HostMesh>(m, "Mesh")
        .def_prop_ro("n_nodes", &HostMesh::n_nodes)
        .def_prop_ro("n_cells", &HostMesh::n_cells)
        .def_prop_ro("coordinate_system", &HostMesh::coord_system)
        .def_prop_rw(
            "boundary_model", [](const HostMesh &mesh) { return mesh.geometry_metadata().boundary_model; },
            [](HostMesh &mesh, axis::topology::BoundaryModel model) {
                auto geometry = mesh.geometry_metadata();
                geometry.boundary_model = model;
                mesh.set_geometry_metadata(geometry);
            })
        .def_prop_ro(
            "cell_mask",
            [](const HostMesh &mesh) {
                // Keep the previous allocation alive even if the mesh mask is replaced.
                using Mask = Kokkos::View<int *, Kokkos::HostSpace>;
                auto view = std::make_unique<Mask>(mesh.cell_mask_view());
                static const int empty = 0;
                const auto *data = view->extent(0) ? view->data() : &empty;
                const std::size_t shape[] = {view->extent(0)};
                nb::capsule owner(view.get(), [](void *p) noexcept { delete static_cast<Mask *>(p); });
                view.release();
                return nb::ndarray<nb::numpy, const int>(data, 1, shape, owner);
            },
            nb::rv_policy::move)
        .def(
            "set_cell_mask",
            [](HostMesh &mesh, nb::object mask_obj) {
                if (mask_obj.is_none()) {
                    mesh.set_cell_mask({});
                    return;
                }
                auto mask = nb::cast<Input<int, 1>>(mask_obj);
                const auto size = mask.shape(0);
                if (size && size != mesh.n_cells()) throw std::invalid_argument("Mesh.set_cell_mask: mask length must match mesh.n_cells");
                require_aligned(mask.data());
                Kokkos::View<int *, Kokkos::HostSpace> view("python_cell_mask", size);
                for (std::size_t i = 0; i < size; ++i) view(i) = mask(i);
                mesh.set_cell_mask(std::move(view));
            },
            "mask"_a = nb::none(), "Attach or clear a per-cell participation mask");

    bind_point_locator(m);

    // ─── StructuredGrid wrapper class ────────────────────────────────────────
    nb::class_<axis::topology::StructuredGrid<Kokkos::HostSpace>>(m, "StructuredGrid")
        .def(
            "__init__",
            [](axis::topology::StructuredGrid<Kokkos::HostSpace> *grid, std::size_t ni, std::size_t nj,
               nb::ndarray<const double, nb::ndim<1>, nb::device::cpu> cx, nb::ndarray<const double, nb::ndim<1>, nb::device::cpu> cy,
               axis::topology::CoordinateSystem coordinate_system) {
                ensure_kokkos();

                Kokkos::View<double *, Kokkos::HostSpace> cx_v("structured_grid_cx", cx.shape(0));
                Kokkos::View<double *, Kokkos::HostSpace> cy_v("structured_grid_cy", cy.shape(0));
                for (std::size_t i = 0; i < cx.shape(0); ++i) cx_v(i) = cx(i);
                for (std::size_t i = 0; i < cy.shape(0); ++i) cy_v(i) = cy(i);

                new (grid) axis::topology::StructuredGrid<Kokkos::HostSpace>(ni, nj, std::move(cx_v), std::move(cy_v), coordinate_system);
            },
            "ni"_a, "nj"_a, "cx"_a, "cy"_a, "coordinate_system"_a = axis::topology::CoordinateSystem::SphericalDeg)
        .def(
            "set_corners",
            [](axis::topology::StructuredGrid<Kokkos::HostSpace> &grid, nb::ndarray<const double, nb::ndim<1>, nb::device::cpu> crx,
               nb::ndarray<const double, nb::ndim<1>, nb::device::cpu> cry) {
                Kokkos::View<double *, Kokkos::HostSpace> crx_v("structured_grid_corner_lon", crx.shape(0));
                Kokkos::View<double *, Kokkos::HostSpace> cry_v("structured_grid_corner_lat", cry.shape(0));
                for (std::size_t i = 0; i < crx.shape(0); ++i) crx_v(i) = crx(i);
                for (std::size_t i = 0; i < cry.shape(0); ++i) cry_v(i) = cry(i);
                grid.set_corners(std::move(crx_v), std::move(cry_v));
            },
            "crx"_a, "cry"_a)
        .def(
            "set_rectilinear_bounds",
            [](axis::topology::StructuredGrid<Kokkos::HostSpace> &grid, nb::ndarray<const double, nb::ndim<1>, nb::device::cpu> lon_bounds,
               nb::ndarray<const double, nb::ndim<1>, nb::device::cpu> lat_bounds) {
                Kokkos::View<double *, Kokkos::HostSpace> lon("structured_lon_bounds", lon_bounds.shape(0));
                Kokkos::View<double *, Kokkos::HostSpace> lat("structured_lat_bounds", lat_bounds.shape(0));
                for (std::size_t i = 0; i < lon_bounds.shape(0); ++i) lon(i) = lon_bounds(i);
                for (std::size_t i = 0; i < lat_bounds.shape(0); ++i) lat(i) = lat_bounds(i);
                grid.set_rectilinear_bounds(std::move(lon), std::move(lat));
            },
            "longitude_bounds"_a, "latitude_bounds"_a)
        .def(
            "set_gaussian_latitude_weights",
            [](axis::topology::StructuredGrid<Kokkos::HostSpace> &grid, nb::ndarray<const double, nb::ndim<1>, nb::device::cpu> weights) {
                Kokkos::View<double *, Kokkos::HostSpace> view("gaussian_latitude_weights", weights.shape(0));
                for (std::size_t i = 0; i < weights.shape(0); ++i) view(i) = weights(i);
                grid.set_gaussian_latitude_weights(std::move(view));
            },
            "weights"_a)
        // Copy the view handles and geometry settings while the GIL excludes setters.
        .def(
            "to_unstructured",
            [](axis::topology::StructuredGrid<Kokkos::HostSpace> grid) {
                nb::gil_scoped_release release;
                return grid.to_unstructured();
            },
            "Convert structured grid to unstructured mesh using the default reconstruction policy")
        .def(
            "to_unstructured",
            [](axis::topology::StructuredGrid<Kokkos::HostSpace> grid, axis::topology::CornerPolicy policy,
               axis::topology::LongitudePeriodicity seam) {
                nb::gil_scoped_release release;
                return grid.to_unstructured(policy, seam);
            },
            "policy"_a, "seam"_a = axis::topology::LongitudePeriodicity{});

    m.def("make_reduced_gaussian_mesh", &make_reduced_gaussian_mesh, "latitude_bounds"_a, "longitude_bounds_by_row"_a, "periodic"_a = true,
          "period"_a = 360.0, "increasing"_a = true, "conforming"_a = true,
          "Create a common CSR mesh from latitude-dependent Gaussian longitude rows");
    m.def("make_multiface_mesh", &make_multiface_mesh, "faces"_a, "connections"_a,
          "coordinate_system"_a = axis::topology::CoordinateSystem::SphericalDeg, "vertex_equivalences"_a = nb::list(),
          "Create a common CSR mesh from structured faces and explicit oriented seam mappings");

    // ─── InterpolationMatrix wrapper class ───────────────────────────────────
    nb::class_<HostMatrix>(m, "Matrix")
        .def_prop_ro("nnz", &HostMatrix::nnz)
        .def_prop_ro("n_src", &HostMatrix::n_src)
        .def_prop_ro("n_dst", &HostMatrix::n_dst)
        .def_prop_ro("is_csr", &HostMatrix::is_csr)
        .def_prop_ro("has_linear_reconstruction", &HostMatrix::has_linear_reconstruction)

        .def_prop_ro(
            "factor_list",
            [](const HostMatrix &matrix) -> nb::ndarray<nb::numpy, const double> {
                auto view = matrix.factor_list();
                std::size_t shape[1] = {view.extent(0)};
                return nb::ndarray<nb::numpy, const double>(view.data_handle(), 1, shape, nb::handle());
            },
            nb::keep_alive<0, 1>(), "Base weights; use apply for field-dependent linear reconstruction")
        .def_prop_ro(
            "factor_col",
            [](const HostMatrix &matrix) -> nb::ndarray<nb::numpy, const axis::index_t> {
                auto view = matrix.factor_col();
                std::size_t shape[1] = {view.extent(0)};
                return nb::ndarray<nb::numpy, const axis::index_t>(view.data_handle(), 1, shape, nb::handle());
            },
            nb::keep_alive<0, 1>(), "Source column indices list")
        .def_prop_ro(
            "factor_row",
            [](const HostMatrix &matrix) -> nb::ndarray<nb::numpy, const axis::index_t> {
                auto view = matrix.factor_row();
                std::size_t shape[1] = {view.extent(0)};
                return nb::ndarray<nb::numpy, const axis::index_t>(view.data_handle(), 1, shape, nb::handle());
            },
            nb::keep_alive<0, 1>(), "Destination row indices list")
        .def_prop_ro(
            "frac_a",
            [](const HostMatrix &matrix) -> nb::ndarray<nb::numpy, const double> {
                auto view = matrix.frac_a();
                std::size_t shape[1] = {view.extent(0)};
                return nb::ndarray<nb::numpy, const double>(view.data_handle(), 1, shape, nb::handle());
            },
            nb::keep_alive<0, 1>(), "Source fractions")
        .def_prop_ro(
            "frac_b",
            [](const HostMatrix &matrix) -> nb::ndarray<nb::numpy, const double> {
                auto view = matrix.frac_b();
                std::size_t shape[1] = {view.extent(0)};
                return nb::ndarray<nb::numpy, const double>(view.data_handle(), 1, shape, nb::handle());
            },
            nb::keep_alive<0, 1>(), "Destination fractions")
        .def_prop_ro(
            "area_a",
            [](const HostMatrix &matrix) -> nb::ndarray<nb::numpy, const double> {
                auto view = matrix.area_a();
                std::size_t shape[1] = {view.extent(0)};
                return nb::ndarray<nb::numpy, const double>(view.data_handle(), 1, shape, nb::handle());
            },
            nb::keep_alive<0, 1>(), "Source cell areas")
        .def_prop_ro(
            "area_b",
            [](const HostMatrix &matrix) -> nb::ndarray<nb::numpy, const double> {
                auto view = matrix.area_b();
                std::size_t shape[1] = {view.extent(0)};
                return nb::ndarray<nb::numpy, const double>(view.data_handle(), 1, shape, nb::handle());
            },
            nb::keep_alive<0, 1>(), "Destination cell areas")

        // to_csr() — convert to CSR format for row-parallel apply
        .def("to_csr", &HostMatrix::to_csr, "Convert internal COO representation to CSR format")

        // to_bytes() — serialize to binary blob via WeightCache (Req 12.5)
        .def(
            "to_bytes",
            [](const HostMatrix &matrix) -> nb::bytes {
                // Query required size
                const std::size_t size = axis::solver::WeightCache::serialize(matrix, nullptr, 0);

                // Allocate buffer and serialize
                std::vector<uint8_t> buf(size);
                axis::solver::WeightCache::serialize(matrix, buf.data(), size);

                // Return as Python bytes object
                return nb::bytes(reinterpret_cast<const char *>(buf.data()), size);
            },
            "Serialize the matrix to a binary blob (WeightCache format)")

        // from_bytes() — static method to deserialize (Req 12.5)
        .def_static(
            "from_bytes",
            [](nb::bytes data) -> HostMatrix {
                ensure_kokkos();
                const auto *ptr = reinterpret_cast<const void *>(data.c_str());
                const std::size_t size = data.size();
                nb::gil_scoped_release release;
                return axis::solver::WeightCache::deserialize<Kokkos::HostSpace>(ptr, size);
            },
            "data"_a, "Deserialize a binary blob (WeightCache format) into a Matrix");

    // ─── Mesh construction ───────────────────────────────────────────────────

    // Make a regular lat-lon mesh
    m.def("make_regular_mesh", &make_regular_mesh, "ni"_a, "nj"_a, "lon_start"_a, "lat_start"_a, "dlon"_a, "dlat"_a,
          "Create a regular lat-lon UnstructuredMesh");

    // Make a projected mesh (e.g. Lambert Conformal)
    m.def("make_projected_mesh", &make_projected_mesh, "ni"_a, "nj"_a, "proj_string"_a, "center_x"_a, "center_y"_a,
          "Create a projected UnstructuredMesh using PROJ");

    // Make an unstructured UGRID mesh
    m.def("make_ugrid_mesh", &make_ugrid_mesh, "node_coords"_a, "conn_offsets"_a, "conn_indices"_a, "cell_mask"_a = nb::none(),
          "coordinate_system"_a = axis::topology::CoordinateSystem::SphericalDeg, "boundary_model"_a = axis::topology::BoundaryModel::Unspecified,
          "Create an unstructured UGRID mesh with optional coordinate and boundary metadata");

    m.def(
        "triangulate_poly_cells",
        [](nb::ndarray<const double, nb::ndim<2>, nb::device::cpu> node_coords,
           nb::ndarray<const axis::index_t, nb::ndim<2>, nb::device::cpu> conn_raw,
           nb::ndarray<const axis::index_t, nb::ndim<1>, nb::device::cpu> n_edges) -> nb::dict {
            ensure_kokkos();

            const std::size_t n_cells = conn_raw.shape(0);
            const std::size_t max_edges = conn_raw.shape(1);

            if (n_edges.shape(0) != n_cells) {
                throw std::invalid_argument("triangulate_poly_cells: n_edges length must match conn_raw.shape(0)");
            }

            std::vector<axis::index_t> conn_indices;
            std::vector<axis::index_t> conn_offsets;
            conn_offsets.push_back(0);

            for (std::size_t c = 0; c < n_cells; ++c) {
                const std::size_t n_cell_edges = static_cast<std::size_t>(n_edges(c));
                if (n_cell_edges > max_edges) {
                    throw std::invalid_argument("triangulate_poly_cells: n_edges[" + std::to_string(c) + "] exceeds conn_raw.shape(1)");
                }
                if (n_cell_edges < 3) {
                    conn_offsets.push_back(conn_indices.size());
                    continue;
                }

                // Triangulate via standard triangle fan from vertex 0 of the cell
                axis::index_t v0 = conn_raw(c, 0) - 1;
                for (std::size_t j = 1; j < n_cell_edges - 1; ++j) {
                    conn_indices.push_back(v0);
                    conn_indices.push_back(conn_raw(c, j) - 1);
                    conn_indices.push_back(conn_raw(c, j + 1) - 1);
                }
                conn_offsets.push_back(conn_indices.size());
            }

            nb::dict res;
            // Return offsets and indices as numpy arrays
            auto off_uniq = std::make_unique<axis::index_t[]>(conn_offsets.size());
            std::copy(conn_offsets.begin(), conn_offsets.end(), off_uniq.get());
            auto ind_uniq = std::make_unique<axis::index_t[]>(conn_indices.size());
            std::copy(conn_indices.begin(), conn_indices.end(), ind_uniq.get());

            axis::index_t *raw_off = off_uniq.release();
            nb::capsule owner_off(raw_off, [](void *p) noexcept { delete[] static_cast<axis::index_t *>(p); });
            std::size_t shape_off[1] = {conn_offsets.size()};

            axis::index_t *raw_ind = ind_uniq.release();
            nb::capsule owner_ind(raw_ind, [](void *p) noexcept { delete[] static_cast<axis::index_t *>(p); });
            std::size_t shape_ind[1] = {conn_indices.size()};

            res["conn_offsets"] = nb::ndarray<nb::numpy, axis::index_t>(raw_off, 1, shape_off, std::move(owner_off));
            res["conn_indices"] = nb::ndarray<nb::numpy, axis::index_t>(raw_ind, 1, shape_ind, std::move(owner_ind));
            return res;
        },
        "node_coords"_a, "conn_raw"_a, "n_edges"_a, "Triangulate general poly cells into standard triangles");

    m.def(
        "parse_scrip_bounds",
        [](nb::ndarray<const double, nb::ndim<2>, nb::device::cpu> lat_bnds,
           nb::ndarray<const double, nb::ndim<2>, nb::device::cpu> lon_bnds) -> nb::dict {
            ensure_kokkos();

            const std::size_t n_cells = lat_bnds.shape(0);
            const std::size_t nv = lat_bnds.shape(1);
            if (n_cells && nv < 3) throw std::invalid_argument("parse_scrip_bounds requires at least three corners");

            if (lon_bnds.shape(0) != n_cells || lon_bnds.shape(1) != nv) {
                throw std::invalid_argument("parse_scrip_bounds: lon_bnds shape must match lat_bnds shape");
            }
            require_aligned(lat_bnds.data());
            require_aligned(lon_bnds.data());
            struct SphericalKey {
                std::int64_t x, y, z;
                bool operator==(const SphericalKey &) const = default;
            };
            struct SphericalHash {
                std::size_t operator()(const SphericalKey &k) const noexcept {
                    std::uint64_t h = static_cast<std::uint64_t>(k.x) * 0x9e3779b97f4a7c15ULL;
                    h ^= static_cast<std::uint64_t>(k.y) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
                    h ^= static_cast<std::uint64_t>(k.z) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
                    return static_cast<std::size_t>(h);
                }
            };

            std::vector<double> node_lons, node_lats;
            std::vector<axis::index_t> conn_offsets{0}, conn_indices;
            {
                nb::gil_scoped_release release;
                constexpr double deg_to_rad = std::numbers::pi / 180.0;
                constexpr double scale = 1e11;
                std::unordered_map<SphericalKey, axis::index_t, SphericalHash> nodes;
                nodes.reserve(elements(n_cells, 2));
                conn_offsets.reserve(n_cells + 1);
                conn_indices.reserve(elements(n_cells, nv));

                for (std::size_t cell = 0; cell < n_cells; ++cell) {
                    const auto begin = conn_indices.size();
                    for (std::size_t v = 0; v < nv; ++v) {
                        const double lat = lat_bnds(cell, v);
                        const double raw_lon = lon_bnds(cell, v);
                        if (!std::isfinite(lat) || !std::isfinite(raw_lon) || std::abs(lat) > 90.0)
                            throw std::invalid_argument("parse_scrip_bounds: expected finite longitudes and latitudes in [-90, 90]");
                        double lon = std::fmod(raw_lon, 360.0);
                        if (lon < 0.0) lon += 360.0;
                        if (lon >= 360.0) lon = 0.0;
                        const double lat_rad = lat * deg_to_rad;
                        const double lon_rad = lon * deg_to_rad;
                        const double cos_lat = std::abs(lat) == 90.0 ? 0.0 : std::cos(lat_rad);
                        const SphericalKey key{std::llround(scale * cos_lat * std::cos(lon_rad)), std::llround(scale * cos_lat * std::sin(lon_rad)),
                                               std::llround(scale * std::sin(lat_rad))};
                        auto [it, inserted] = nodes.try_emplace(key, static_cast<axis::index_t>(node_lons.size()));
                        if (inserted) {
                            node_lons.push_back(lon);
                            node_lats.push_back(lat);
                        }
                        if (conn_indices.size() == begin || conn_indices.back() != it->second) conn_indices.push_back(it->second);
                    }
                    if (conn_indices.size() > begin + 1 && conn_indices.back() == conn_indices[begin]) conn_indices.pop_back();
                    if (conn_indices.size() - begin < 3)
                        throw std::invalid_argument("parse_scrip_bounds: a cell has fewer than three vertices after welding");
                    conn_offsets.push_back(static_cast<axis::index_t>(conn_indices.size()));
                }
            }
            auto to_array = []<typename T>(const std::vector<T> &values) {
                auto buffer = std::make_unique_for_overwrite<T[]>(values.size());
                std::copy(values.begin(), values.end(), buffer.get());
                return owned_array(std::move(buffer), {values.size()});
            };
            nb::dict result;
            result["node_lon"] = to_array(node_lons);
            result["node_lat"] = to_array(node_lats);
            result["conn_offsets"] = to_array(conn_offsets);
            result["conn_indices"] = to_array(conn_indices);
            return result;
        },
        "lat_bnds"_a, "lon_bnds"_a, "Parse SCRIP-style cell bounds to unstructured nodes and connectivity in C++");

    // Expose GmshWriter ASCII exporter
    m.def(
        "write_gmsh", [](const std::string &filepath, const HostMesh &mesh) { axis::topology::GmshWriter::write<Kokkos::HostSpace>(filepath, mesh); },
        "filepath"_a, "mesh"_a, "Write an UnstructuredMesh to a Gmsh .msh v2.2 ASCII file");

    m.def(
        "generate_mesh_from_rules",
        [](const nb::dict &config) -> HostMesh {
            ensure_kokkos();
            axis::ingest::GridRulesParams rules;

            std::string kind_str = nb::cast<std::string>(config["kind"]);
            rules.kind = kind_str;

            if (config.contains("bbox_min_x")) rules.min_x = nb::cast<double>(config["bbox_min_x"]);
            if (config.contains("bbox_max_x")) rules.max_x = nb::cast<double>(config["bbox_max_x"]);
            if (config.contains("bbox_min_y")) rules.min_y = nb::cast<double>(config["bbox_min_y"]);
            if (config.contains("bbox_max_y")) rules.max_y = nb::cast<double>(config["bbox_max_y"]);
            if (config.contains("r_x")) rules.r_x = nb::cast<double>(config["r_x"]);
            if (config.contains("r_y")) rules.r_y = nb::cast<double>(config["r_y"]);
            if (config.contains("gaussian_n")) rules.gaussian_n = nb::cast<axis::index_t>(config["gaussian_n"]);
            if (config.contains("proj_string")) rules.proj_string = nb::cast<std::string>(config["proj_string"]);

            nb::gil_scoped_release release;
            return axis::topology::RuleGenerator::generate<Kokkos::HostSpace>(rules);
        },
        "config"_a, "Generate an UnstructuredMesh using abstract mathematical rules");

    m.def(
        "reconstruct_gradient",
        [](nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> cell_values,
           nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu> centroids,
           nb::ndarray<const axis::index_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> adj_offsets,
           nb::ndarray<const axis::index_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> adj_indices,
           bool use_limiter) -> nb::ndarray<nb::numpy, double> {
            ensure_kokkos();

            std::size_t n_cells = cell_values.shape(0);
            if (centroids.shape(0) != n_cells || centroids.shape(1) != 3) {
                throw std::invalid_argument("centroids shape must be (n_cells, 3)");
            }
            if (adj_offsets.shape(0) != n_cells + 1) {
                throw std::invalid_argument("adj_offsets shape must be (n_cells + 1)");
            }

            require_aligned(cell_values.data());
            require_aligned(centroids.data());
            require_aligned(adj_offsets.data());
            require_aligned(adj_indices.data());
            if (adj_offsets(0) != 0 || !std::cmp_equal(adj_offsets(n_cells), adj_indices.shape(0)))
                throw std::invalid_argument("adj_offsets must span all adjacency indices");
            for (std::size_t i = 0; i < n_cells; ++i)
                if (adj_offsets(i) > adj_offsets(i + 1)) throw std::invalid_argument("adj_offsets must be nondecreasing");
            for (std::size_t i = 0; i < adj_indices.shape(0); ++i)
                if (!std::cmp_less(adj_indices(i), n_cells) || adj_indices(i) < 0)
                    throw std::invalid_argument("adj_indices must reference existing cells");

            auto out_grad_uniq = std::make_unique<double[]>(elements(n_cells, 3));
            double *out_ptr = out_grad_uniq.get();

            Kokkos::View<const double *, Kokkos::HostSpace> val_view(cell_values.data(), n_cells);
            Kokkos::View<const double *[3], Kokkos::HostSpace> cent_view(centroids.data(), n_cells);
            Kokkos::View<const axis::index_t *, Kokkos::HostSpace> off_view(adj_offsets.data(), n_cells + 1);
            Kokkos::View<const axis::index_t *, Kokkos::HostSpace> ind_view(adj_indices.data(), adj_indices.shape(0));
            Kokkos::View<double *[3], Kokkos::HostSpace> grad_view(out_ptr, n_cells);

            {
                nb::gil_scoped_release release;
                axis::solver::GradientReconstructor<Kokkos::HostSpace>::compute(val_view, cent_view, off_view, ind_view, grad_view, use_limiter);
            }

            double *raw_ptr = out_grad_uniq.release();
            nb::capsule owner(raw_ptr, [](void *p) noexcept { delete[] static_cast<double *>(p); });
            std::size_t shape[2] = {n_cells, 3};
            return nb::ndarray<nb::numpy, double>(raw_ptr, 2, shape, std::move(owner));
        },
        "cell_values"_a, "centroids"_a, "adj_offsets"_a, "adj_indices"_a, "use_limiter"_a = false,
        "Reconstruct cell-centered linear gradients via least-squares over CSR neighbors");

    // Make a named grid (Req 12.4)
    m.def(
        "make_named_mesh",
        [](const std::string &name) -> HostMesh {
            ensure_kokkos();
            nb::gil_scoped_release release;
            return axis::topology::NamedGridRegistry::generate<Kokkos::HostSpace>(name);
        },
        "name"_a, "Generate a named grid (e.g., 'O32', 'F64')");

    // ─── Weight generation (Req 12.2) ────────────────────────────────────────

    // Copy mesh metadata before releasing the GIL. Mesh.boundary_model is writable from Python.
    // Simple overload: method enum only
    m.def(
        "generate_weights",
        [](HostMesh src, HostMesh dst, axis::solver::InterpolationMethod method) -> HostMatrix {
            ensure_kokkos();
            axis::solver::RegridConfig cfg;
            cfg.method = method;
            cfg.unmapped = axis::solver::UnmappedAction::Ignore;
            nb::gil_scoped_release release;
            auto matrix = axis::solver::WeightGenerator::generate<Kokkos::HostSpace>(src, dst, cfg);
            matrix.to_csr();
            return matrix;
        },
        "src_mesh"_a, "dst_mesh"_a, "method"_a, "Generate interpolation weights between src and dst meshes");

    // Dict-based overload: full RegridConfig (Req 12.2)
    m.def(
        "generate_weights",
        [](HostMesh src, HostMesh dst, const nb::dict &config) -> HostMatrix {
            ensure_kokkos();
            axis::solver::RegridConfig cfg = parse_regrid_config(config);
            nb::gil_scoped_release release;
            auto matrix = axis::solver::WeightGenerator::generate<Kokkos::HostSpace>(src, dst, cfg);
            matrix.to_csr();
            return matrix;
        },
        "src_mesh"_a, "dst_mesh"_a, "config"_a, "Generate interpolation weights with a RegridConfig dictionary");

    m.def(
        "_generate_local_weight_block",
        [](HostMesh src, HostMesh dst, const nb::dict &config) -> HostMatrix {
            ensure_kokkos();
            const auto cfg = parse_regrid_config(config);
            nb::gil_scoped_release release;
            return axis::detail::generate_local_weight_block(src, dst, cfg);
        },
        "src_mesh"_a, "dst_mesh"_a, "config"_a, "Generate a weight block with mesh-local row and column indices");

    m.def(
        "_conservative_tile_bounds",
        [](HostMesh mesh) {
            ensure_kokkos();
            axis::solver::RegridConfig config;
            config.method = axis::solver::InterpolationMethod::Conservative1stOrder;
            config.line_type = axis::solver::LineType::GreatCircle;
            nb::gil_scoped_release release;
            auto geometry = axis::distributed::detail::search_geometry(mesh, config);
            std::vector<float> bounds(6);
            for (int d = 0; d < 3; ++d) {
                bounds[d] = std::numeric_limits<float>::infinity();
                bounds[d + 3] = -bounds[d];
                for (std::size_t i = 0; i < mesh.n_cells(); ++i) {
                    bounds[d] = std::min(bounds[d], geometry.boxes(i, d));
                    bounds[d + 3] = std::max(bounds[d + 3], geometry.boxes(i, d + 3));
                }
            }
            return bounds;
        },
        "mesh"_a, "Return great-circle conservative bounds for a mesh tile");

    m.def(
        "_stencil_query_points",
        [](HostMesh mesh, const nb::dict &config) {
            ensure_kokkos();
            const auto cfg = parse_regrid_config(config);
            const auto n_cells = mesh.n_cells();
            auto points = std::make_unique<double[]>(elements(n_cells, 3));
            {
                nb::gil_scoped_release release;
                auto geometry = axis::distributed::detail::search_geometry(mesh, cfg);
                for (std::size_t i = 0; i < n_cells; ++i)
                    for (int d = 0; d < 3; ++d) points[i * 3 + d] = geometry.points(i, d);
            }
            return owned_array(std::move(points), {n_cells, 3});
        },
        "mesh"_a, "config"_a);

    m.def("_linear_source_columns", [](const HostMatrix &matrix) {
        const auto &data = matrix.linear_reconstruction();
        if (!data.enabled) throw std::invalid_argument("matrix has no linear reconstruction");
        std::vector<axis::index_t> columns;
        {
            nb::gil_scoped_release release;
            std::vector<bool> active(matrix.n_src()), required(matrix.n_src());
            const auto cells = matrix.factor_col();
            for (std::size_t k = 0; k < cells.extent(0); ++k) {
                const auto cell = cells(k);
                if (cell < 0 || static_cast<std::size_t>(cell) >= matrix.n_src())
                    throw std::invalid_argument("linear reconstruction column is outside the source extent");
                active[cell] = required[cell] = true;
            }
            for (std::size_t cell = 0; cell < active.size(); ++cell)
                if (active[cell])
                    for (auto k = data.neighbor_offsets(cell); k < data.neighbor_offsets(cell + 1); ++k) required[data.neighbors(k)] = true;
            for (std::size_t cell = 0; cell < required.size(); ++cell)
                if (required[cell]) columns.push_back(static_cast<axis::index_t>(cell));
        }
        auto result = std::make_unique_for_overwrite<axis::index_t[]>(columns.size());
        std::copy(columns.begin(), columns.end(), result.get());
        return owned_array(std::move(result), {columns.size()});
    });

    bind_apply<double>(m);
    bind_apply<float>(m);

    m.def(
        "check_conservation",
        [](const HostMatrix &matrix, Input<double, 1> src_arr, Input<double, 1> dst_arr, axis::solver::NormType norm_type) -> nb::dict {
            ensure_kokkos();

            if (src_arr.shape(0) != matrix.n_src() || dst_arr.shape(0) != matrix.n_dst())
                throw std::invalid_argument("source and destination sizes must match the matrix dimensions");
            auto report = [&] {
                nb::gil_scoped_release release;
                std::vector<double> src_scratch, dst_scratch;
                axis::field_view<const double, 1> src_view(contiguous_ptr_or_pack<double>(src_arr, src_scratch), matrix.n_src());
                axis::field_view<const double, 1> dst_view(contiguous_ptr_or_pack<double>(dst_arr, dst_scratch), matrix.n_dst());
                return axis::solver::check_conservation<Kokkos::HostSpace>(src_view, dst_view, matrix, norm_type);
            }();

            nb::dict result;
            result["src_integral"] = report.src_integral;
            result["dst_integral"] = report.dst_integral;
            result["absolute_error"] = report.absolute_error;
            result["relative_error"] = report.relative_error;
            return result;
        },
        "matrix"_a, "src"_a, "dst"_a, "norm_type"_a = axis::solver::NormType::DstArea, "Check conservation between source and destination fields");

    // ─── Tripolar grid detection ─────────────────────────────────────────────

    m.def(
        "detect_tripolar_grid",
        [](const HostMesh &mesh, std::size_t ni, std::size_t nj) -> nb::dict {
            ensure_kokkos();
            auto info = axis::detail::detect_tripolar_grid<Kokkos::HostSpace>(mesh, ni, nj);
            nb::dict res;
            res["is_tripolar"] = info.is_tripolar;
            res["ni"] = info.ni;
            res["nj"] = info.nj;
            res["seam_lat"] = info.seam_lat;
            res["seam_lon_center"] = info.seam_lon_center;
            return res;
        },
        "mesh"_a, "ni"_a, "nj"_a, "Detect whether an unstructured mesh represents a folded tripolar grid");

    // ─── Regular and Rectilinear grid detection ──────────────────────────────

    m.def(
        "detect_regular_grid",
        [](const HostMesh &mesh) -> nb::dict {
            ensure_kokkos();
            auto info = axis::detail::detect_regular_grid<Kokkos::HostSpace>(mesh);
            nb::dict res;
            res["is_regular"] = info.is_regular;
            res["lon_min"] = info.lon_min;
            res["lon_max"] = info.lon_max;
            res["delta_lon"] = info.delta_lon;
            res["lat_min"] = info.lat_min;
            res["lat_max"] = info.lat_max;
            res["delta_lat"] = info.delta_lat;
            res["ni"] = info.ni;
            res["nj"] = info.nj;
            return res;
        },
        "mesh"_a, "Detect whether an unstructured mesh represents a uniform regular lat-lon grid");

    m.def(
        "detect_rectilinear_grid",
        [](const HostMesh &mesh) -> nb::dict {
            ensure_kokkos();
            auto info = axis::detail::detect_rectilinear_grid<Kokkos::HostSpace>(mesh);
            nb::dict res;
            res["is_rectilinear"] = info.is_rectilinear;
            res["ni"] = info.ni;
            res["nj"] = info.nj;

            if (info.is_rectilinear) {
                std::vector<double> unique_lons(info.unique_lons.extent(0));
                for (std::size_t i = 0; i < unique_lons.size(); ++i) {
                    unique_lons[i] = info.unique_lons(i);
                }
                std::vector<double> unique_lats(info.unique_lats.extent(0));
                for (std::size_t j = 0; j < unique_lats.size(); ++j) {
                    unique_lats[j] = info.unique_lats(j);
                }
                res["unique_lons"] = unique_lons;
                res["unique_lats"] = unique_lats;
            } else {
                res["unique_lons"] = std::vector<double>{};
                res["unique_lats"] = std::vector<double>{};
            }
            return res;
        },
        "mesh"_a, "Detect whether an unstructured mesh represents a non-uniform rectilinear grid");

    // ─── Adjust by fraction ──────────────────────────────────────────────────

    m.def(
        "adjust_by_fraction",
        [](nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::device::cpu> dst_arr, Input<double, 1> frac_b) {
            ensure_kokkos();
            const std::size_t n = dst_arr.shape(0);
            if (frac_b.shape(0) != n) {
                throw std::invalid_argument("dst and frac_b dimensions must match");
            }
            if (n > 1 && dst_arr.stride(0) != 1) throw std::invalid_argument("destination must be contiguous for in-place adjustment");
            require_aligned(dst_arr.data());
            nb::gil_scoped_release release;
            std::vector<double> packed;
            axis::field_view<double, 1> dst_view(dst_arr.data(), n);
            axis::field_view<const double, 1> frac_view(contiguous_ptr_or_pack<double>(frac_b, packed), n);
            axis::solver::adjust_by_fraction<Kokkos::HostSpace>(dst_view, frac_view);
        },
        "dst"_a.noconvert(), "frac_b"_a, "Adjust destination field by fraction (modified in-place)");

    // ─── Vector weight generation ───────────────────────────────────────────

    m.def(
        "generate_vector_weights",
        [](HostMesh src, HostMesh dst, Input<double, 1> src_alpha, Input<double, 1> dst_alpha,
           const nb::dict &config) -> std::pair<HostMatrix, HostMatrix> {
            ensure_kokkos();

            axis::solver::RegridConfig cfg = parse_regrid_config(config);

            if (src_alpha.shape(0) != src.n_cells() || dst_alpha.shape(0) != dst.n_cells())
                throw std::invalid_argument("rotation angle lengths must match the source and destination cell counts");
            nb::gil_scoped_release release;
            std::vector<double> src_scratch, dst_scratch;
            Kokkos::View<const double *, Kokkos::HostSpace> src_rot_view(contiguous_ptr_or_pack<double>(src_alpha, src_scratch), src.n_cells());
            Kokkos::View<const double *, Kokkos::HostSpace> dst_rot_view(contiguous_ptr_or_pack<double>(dst_alpha, dst_scratch), dst.n_cells());

            axis::solver::GridRotation<Kokkos::HostSpace> src_rot{src_rot_view};
            axis::solver::GridRotation<Kokkos::HostSpace> dst_rot{dst_rot_view};

            auto [W_u, W_v] = axis::solver::VectorWeightGenerator<Kokkos::HostSpace>::generate(src, dst, src_rot, dst_rot, cfg);

            W_u.to_csr();
            W_v.to_csr();
            return std::make_pair(std::move(W_u), std::move(W_v));
        },
        "src_mesh"_a, "dst_mesh"_a, "src_alpha"_a, "dst_alpha"_a, "config"_a,
        "Generate coupled vector interpolation weights for U and V wind components");

    m.def(
        "vector_transform",
        [](HostMatrix &W_u, HostMatrix &W_v, Input<double, 2> u,
           Input<double, 2> v) -> std::pair<nb::ndarray<nb::numpy, double>, nb::ndarray<nb::numpy, double>> {
            ensure_kokkos();

            const std::size_t n_src = u.shape(0);
            const std::size_t n_vars = u.shape(1);
            if (v.shape(0) != n_src || v.shape(1) != n_vars) {
                throw std::invalid_argument("vector_transform: u and v must have identical shapes (n_src, n_vars)");
            }
            const auto combined_rows = elements(2, n_src);
            if (combined_rows != W_u.n_src() || W_v.n_src() != W_u.n_src() || W_v.n_dst() != W_u.n_dst())
                throw std::invalid_argument("vector_transform: weight dimensions must match both components");
            require_aligned(u.data());
            require_aligned(v.data());
            W_u.to_csr();
            W_v.to_csr();
            const auto n_dst = W_u.n_dst();
            auto dst_u = std::make_unique<double[]>(elements(n_dst, n_vars));
            auto dst_v = std::make_unique<double[]>(elements(n_dst, n_vars));
            if (n_vars && n_dst) {
                nb::gil_scoped_release release;
                std::vector<double> uv(elements(combined_rows, n_vars));
                for (std::size_t var = 0; var < n_vars; ++var) {
                    for (std::size_t i = 0; i < n_src; ++i) {
                        uv[i + var * combined_rows] = u(i, var);
                        uv[i + n_src + var * combined_rows] = v(i, var);
                    }
                }
                const Kokkos::LayoutLeft src_layout(combined_rows, n_vars), dst_layout(n_dst, n_vars);
                run_batch(W_u, uv.data(), dst_u.get(), src_layout, dst_layout, false, 1.0);
                run_batch(W_v, uv.data(), dst_v.get(), src_layout, dst_layout, false, 1.0);
            }
            return std::make_pair(owned_array(std::move(dst_u), {n_dst, n_vars}, true), owned_array(std::move(dst_v), {n_dst, n_vars}, true));
        },
        "W_u"_a, "W_v"_a, "u"_a, "v"_a, "Perform coupled SpMV remapping for vector fields");

#ifdef AXIS_HAVE_NETCDF
    m.def(
        "write_esmf",
        [](const std::string &filepath, const HostMatrix &matrix) { axis::io::EsmfWeightIO<Kokkos::HostSpace>::write_esmf(filepath, matrix); },
        "filepath"_a, "matrix"_a, "Write the interpolation weights matrix to an ESMF netCDF file");

    m.def(
        "read_esmf",
        [](const std::string &filepath) -> HostMatrix {
            ensure_kokkos();
            return axis::io::EsmfWeightIO<Kokkos::HostSpace>::read_esmf(filepath);
        },
        "filepath"_a, "Read the interpolation weights matrix from an ESMF netCDF file");
#endif

    bind_vertical_conservative(m);

    // ─── Vertical Tension Spline interpolation ──────────────────────────────

    m.def(
        "interpolate_vertical",
        [](nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu> src_field,
           nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> src_levels_1d,
           nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> dst_levels_1d, double tension) -> nb::ndarray<nb::numpy, double> {
            ensure_kokkos();

            std::size_t n_col = src_field.shape(0);
            std::size_t n_src_lev = src_field.shape(1);
            std::size_t n_dst_lev = dst_levels_1d.shape(0);

            if (src_levels_1d.shape(0) != n_src_lev) {
                throw std::invalid_argument("src_levels size must match src_field levels dimension");
            }

            // Exception-safe unique_ptr allocation
            auto dst_uniq = std::make_unique<double[]>(elements(n_col, n_dst_lev));
            double *dst_ptr = dst_uniq.get();

            require_aligned(src_field.data());
            require_aligned(src_levels_1d.data());
            require_aligned(dst_levels_1d.data());
            Kokkos::View<const double **, Kokkos::HostSpace> src_view(src_field.data(), n_col, n_src_lev);
            Kokkos::View<double **, Kokkos::HostSpace> dst_view(dst_ptr, n_col, n_dst_lev);
            Kokkos::View<const double *, Kokkos::HostSpace> src_lev_view(src_levels_1d.data(), n_src_lev);
            Kokkos::View<const double *, Kokkos::HostSpace> dst_lev_view(dst_levels_1d.data(), n_dst_lev);

            {
                nb::gil_scoped_release release;
                axis::solver::VerticalRegridder<Kokkos::HostSpace>::interpolate(src_view, dst_view, src_lev_view, dst_lev_view, tension);
            }

            // Relinquish ownership to Python capsule
            double *raw_ptr = dst_uniq.release();
            nb::capsule owner(raw_ptr, [](void *p) noexcept { delete[] static_cast<double *>(p); });
            std::size_t shape[2] = {n_col, n_dst_lev};
            return nb::ndarray<nb::numpy, double>(raw_ptr, 2, shape, std::move(owner));
        },
        "src_field"_a, "src_levels"_a, "dst_levels"_a, "tension"_a = 0.0, "Interpolate vertical 2D profiles using 1D uniform coordinates");

    m.def(
        "interpolate_vertical_varying",
        [](nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu> src_field,
           nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu> src_levels_2d,
           nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu> dst_levels_2d, double tension) -> nb::ndarray<nb::numpy, double> {
            ensure_kokkos();

            std::size_t n_col = src_field.shape(0);
            std::size_t n_src_lev = src_field.shape(1);
            std::size_t n_dst_lev = dst_levels_2d.shape(1);

            if (src_levels_2d.shape(0) != n_col || src_levels_2d.shape(1) != n_src_lev) {
                throw std::invalid_argument("src_levels shape must match src_field shape");
            }
            if (dst_levels_2d.shape(0) != n_col) {
                throw std::invalid_argument("dst_levels column dimension must match src_field");
            }

            // Exception-safe unique_ptr allocation
            auto dst_uniq = std::make_unique<double[]>(elements(n_col, n_dst_lev));
            double *dst_ptr = dst_uniq.get();

            require_aligned(src_field.data());
            require_aligned(src_levels_2d.data());
            require_aligned(dst_levels_2d.data());
            Kokkos::View<const double **, Kokkos::HostSpace> src_view(src_field.data(), n_col, n_src_lev);
            Kokkos::View<double **, Kokkos::HostSpace> dst_view(dst_ptr, n_col, n_dst_lev);
            Kokkos::View<const double **, Kokkos::HostSpace> src_lev_view(src_levels_2d.data(), n_col, n_src_lev);
            Kokkos::View<const double **, Kokkos::HostSpace> dst_lev_view(dst_levels_2d.data(), n_col, n_dst_lev);

            {
                nb::gil_scoped_release release;
                axis::solver::VerticalRegridder<Kokkos::HostSpace>::interpolate(src_view, dst_view, src_lev_view, dst_lev_view, tension);
            }

            // Relinquish ownership to Python capsule
            double *raw_ptr = dst_uniq.release();
            nb::capsule owner(raw_ptr, [](void *p) noexcept { delete[] static_cast<double *>(p); });
            std::size_t shape[2] = {n_col, n_dst_lev};
            return nb::ndarray<nb::numpy, double>(raw_ptr, 2, shape, std::move(owner));
        },
        "src_field"_a, "src_levels"_a, "dst_levels"_a, "tension"_a = 0.0, "Interpolate vertical 2D profiles using 2D spatially-varying coordinates");

    // ─── Unified Vec3 Class ──────────────────────────────────────────────────
    nb::class_<axis::detail::Vec3>(m, "Vec3")
        .def(nb::init<double, double, double>())
        .def_rw("x", &axis::detail::Vec3::x)
        .def_rw("y", &axis::detail::Vec3::y)
        .def_rw("z", &axis::detail::Vec3::z);

    // ─── Spherical Geometry math ─────────────────────────────────────────────
    m.def(
        "lonlat_to_xyz",
        [](double lon, double lat) -> axis::detail::Vec3 {
            auto v = axis::detail::spherical::lonlat_to_xyz(lon, lat);
            return axis::detail::Vec3{v.x, v.y, v.z};
        },
        "lon"_a, "lat"_a, "Convert lon/lat in radians to 3D Cartesian position vector");

    m.def(
        "xyz_to_lonlat",
        [](const axis::detail::Vec3 &p) -> std::pair<double, double> {
            axis::detail::spherical::Vec3 v{p.x, p.y, p.z};
            double lon, lat;
            axis::detail::spherical::xyz_to_lonlat(v, lon, lat);
            return {lon, lat};
        },
        "p"_a, "Convert 3D Cartesian position vector back to lon/lat in radians");

    m.def(
        "robust_orient_sphere",
        [](const axis::detail::Vec3 &a, const axis::detail::Vec3 &b, const axis::detail::Vec3 &c) -> double {
            axis::detail::spherical::Vec3 va{a.x, a.y, a.z};
            axis::detail::spherical::Vec3 vb{b.x, b.y, b.z};
            axis::detail::spherical::Vec3 vc{c.x, c.y, c.z};
            return axis::detail::spherical::robust_orient_sphere(va, vb, vc);
        },
        "a"_a, "b"_a, "c"_a, "Compute orientation sign of C relative to arc A->B using adaptive predicates");

    m.def(
        "great_circle_arc_intersection",
        [](const axis::detail::Vec3 &a1, const axis::detail::Vec3 &a2, const axis::detail::Vec3 &b1, const axis::detail::Vec3 &b2) -> nb::object {
            axis::detail::spherical::Vec3 va1{a1.x, a1.y, a1.z};
            axis::detail::spherical::Vec3 va2{a2.x, a2.y, a2.z};
            axis::detail::spherical::Vec3 vb1{b1.x, b1.y, b1.z};
            axis::detail::spherical::Vec3 vb2{b2.x, b2.y, b2.z};
            axis::detail::spherical::Vec3 vp;
            if (axis::detail::spherical::great_circle_arc_intersection(va1, va2, vb1, vb2, vp)) {
                return nb::cast(axis::detail::Vec3{vp.x, vp.y, vp.z});
            }
            return nb::none();
        },
        "a1"_a, "a2"_a, "b1"_a, "b2"_a, "Compute the exact intersection Vec3 of great-circle arcs A1->A2 and B1->B2, or None");

    // ─── Gnomonic Tangent Projection Math ────────────────────────────────────
    m.def(
        "gnomonic_forward",
        [](const axis::detail::Vec3 &center, const axis::detail::Vec3 &point) -> std::pair<double, double> {
            double u, v;
            axis::detail::GnomonicProjector::forward(center, point, u, v);
            return {u, v};
        },
        "center"_a, "point"_a, "Project point on the sphere onto the tangent plane at center");

    m.def(
        "gnomonic_inverse",
        [](const axis::detail::Vec3 &center, double u, double v) -> axis::detail::Vec3 {
            return axis::detail::GnomonicProjector::inverse(center, u, v);
        },
        "center"_a, "u"_a, "v"_a, "Reconstruct a unit-sphere point from tangent-plane coordinates");

    m.def(
        "bilinear_weights",
        [](nb::ndarray<const double, nb::ndim<1>, nb::device::cpu> quad_u, nb::ndarray<const double, nb::ndim<1>, nb::device::cpu> quad_v, double pu,
           double pv) -> nb::object {
            if (quad_u.shape(0) != 4 || quad_v.shape(0) != 4) {
                throw std::invalid_argument("quad_u and quad_v must have exactly 4 vertices");
            }
            double weights[4];
            bool ok = axis::detail::GnomonicProjector::bilinear_weights(quad_u.data(), quad_v.data(), pu, pv, weights);
            if (ok) {
                std::vector<double> out_weights(weights, weights + 4);
                return nb::cast(out_weights);
            }
            return nb::none();
        },
        "quad_u"_a, "quad_v"_a, "pu"_a, "pv"_a, "Solve the inverse bilinear problem for point pu, pv in quadrilateral");

    // ─── SphericalPolygon 32 Capacity Struct ─────────────────────────────────
    nb::class_<axis::detail::SphericalPolygon<32>>(m, "SphericalPolygon")
        .def(nb::init<>())
        .def_rw("n", &axis::detail::SphericalPolygon<32>::n)
        .def("area", &axis::detail::SphericalPolygon<32>::area)
        .def(
            "add_vertex",
            [](axis::detail::SphericalPolygon<32> &poly, const axis::detail::Vec3 &v) {
                if (poly.n >= 32) {
                    throw std::runtime_error("Polygon vertex capacity (32) exceeded");
                }
                poly.verts[poly.n++] = v;
            },
            "v"_a, "Add a unit-sphere Cartesian position vector vertex to the polygon");
}
