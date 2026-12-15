// SPDX-License-Identifier: Apache-2.0
// AXIS — Arbitrary eXgrid Interpolation Solver
// Copyright (c) HELM Project Contributors

/// @file src/solver/weight_generator_bilinear_rect_nonuniform.cpp
/// @brief Non-uniform rectilinear grid bilinear interpolation fast-path.

#include <Kokkos_Core.hpp>
#include <axis/detail/regular_grid_detector.hpp>
#include <axis/solver/interpolation_matrix.hpp>
#include <axis/solver/regrid_config.hpp>
#include <axis/topology/unstructured_mesh.hpp>
#include <axis/types.hpp>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace axis::solver {

template <class MemorySpace>
InterpolationMatrix<MemorySpace> generate_bilinear_rect_nonuniform(const topology::UnstructuredMesh<MemorySpace> &src_mesh,
                                                                   const topology::UnstructuredMesh<MemorySpace> &dst_mesh,
                                                                   const RegridConfig &config, const detail::RectilinearGridInfo &src_rect_info) {
    const std::size_t n_src = src_mesh.n_cells();
    const std::size_t n_dst = dst_mesh.n_cells();

    const std::size_t ni = src_rect_info.ni;
    const std::size_t nj = src_rect_info.nj;

    // Retrieve unique cell boundary coordinates (HostSpace)
    auto unique_lons = src_rect_info.unique_lons;
    auto unique_lats = src_rect_info.unique_lats;

    // Build unique cell center coordinate arrays on host
    std::vector<double> unique_center_lons(ni);
    for (std::size_t i = 0; i < ni; ++i) {
        unique_center_lons[i] = 0.5 * (unique_lons(i) + unique_lons(i + 1));
    }
    std::vector<double> unique_center_lats(nj);
    for (std::size_t j = 0; j < nj; ++j) {
        unique_center_lats[j] = 0.5 * (unique_lats(j) + unique_lats(j + 1));
    }

    const auto seam = src_mesh.geometry_metadata().longitude_periodicity;
    const double period = seam.period;
    const auto cs = src_mesh.coord_system();
    const bool spherical = cs == topology::CoordinateSystem::SphericalDeg || cs == topology::CoordinateSystem::SphericalRad;
    const bool periodic = spherical && (seam.periodic || std::abs(unique_lons(ni) - unique_lons(0) - period) < 1.0e-10 * period);
    const auto source_nodes = src_mesh.node_coords();
    const bool reverse_lon = source_nodes(1, 0) < source_nodes(0, 0);
    const bool reverse_lat = source_nodes(ni + 1, 1) < source_nodes(0, 1);

    // Retrieve destination centroids
    const auto &offsets = dst_mesh.conn_offsets_view();
    const auto &indices = dst_mesh.conn_indices_view();
    const auto &coords = dst_mesh.node_coords_view();

    std::vector<double> weights_vec;
    std::vector<index_t> rows_vec;
    std::vector<index_t> cols_vec;
    weights_vec.reserve(n_dst * 4);
    rows_vec.reserve(n_dst * 4);
    cols_vec.reserve(n_dst * 4);

    for (std::size_t c = 0; c < n_dst; ++c) {
        auto start = static_cast<std::size_t>(offsets(c));
        auto end = static_cast<std::size_t>(offsets(c + 1));
        std::size_t n_verts = end - start;

        double lon_sum = 0.0;
        double lat_sum = 0.0;
        for (std::size_t v = start; v < end; ++v) {
            auto node_idx = static_cast<std::size_t>(indices(v));
            lon_sum += coords(node_idx, 0);
            lat_sum += coords(node_idx, 1);
        }

        double lon_d = lon_sum / static_cast<double>(n_verts);
        double lat_d = lat_sum / static_cast<double>(n_verts);

        if (periodic) {
            const double offset = lon_d - unique_center_lons.front();
            lon_d = unique_center_lons.front() + offset - std::floor(offset / period) * period;
        }

        auto lower_center = [](const auto &centers, double position) {
            return std::distance(centers.begin(), std::upper_bound(centers.begin(), centers.end(), position)) - 1;
        };
        const auto last_i = static_cast<std::ptrdiff_t>(ni - 1);
        const auto last_j = static_cast<std::ptrdiff_t>(nj - 1);
        auto i = std::clamp(lower_center(unique_center_lons, lon_d), std::ptrdiff_t{0}, periodic ? last_i : std::max(std::ptrdiff_t{0}, last_i - 1));
        auto j = std::clamp(lower_center(unique_center_lats, lat_d), std::ptrdiff_t{0}, std::max(std::ptrdiff_t{0}, last_j - 1));
        const bool wraps = periodic && i == last_i;
        auto i1 = wraps ? 0 : std::min(i + 1, last_i);
        auto j1 = std::min(j + 1, last_j);
        const double x0 = unique_center_lons[i];
        const double x1 = unique_center_lons[i1] + (wraps ? period : 0.0);
        const double y0 = unique_center_lats[j];
        const double y1 = unique_center_lats[j1];
        const double tx = x0 == x1 ? 0.0 : std::clamp((lon_d - x0) / (x1 - x0), 0.0, 1.0);
        const double ty = y0 == y1 ? 0.0 : std::clamp((lat_d - y0) / (y1 - y0), 0.0, 1.0);

        if (reverse_lon) {
            i = last_i - i;
            i1 = last_i - i1;
        }
        if (reverse_lat) {
            j = last_j - j;
            j1 = last_j - j1;
        }

        std::size_t src_idx[4] = {
            static_cast<std::size_t>(j) * ni + static_cast<std::size_t>(i), static_cast<std::size_t>(j) * ni + static_cast<std::size_t>(i1),
            static_cast<std::size_t>(j1) * ni + static_cast<std::size_t>(i), static_cast<std::size_t>(j1) * ni + static_cast<std::size_t>(i1)};

        double wts[4] = {(1.0 - tx) * (1.0 - ty), tx * (1.0 - ty), (1.0 - tx) * ty, tx * ty};

        for (int k = 0; k < 4; ++k) {
            weights_vec.push_back(wts[k]);
            rows_vec.push_back(static_cast<index_t>(c));
            cols_vec.push_back(static_cast<index_t>(src_idx[k]));
        }
    }

    // Mirror to Target MemorySpace and build InterpolationMatrix
    const std::size_t nnz = weights_vec.size();
    Kokkos::View<double *, MemorySpace> factor_list("factor_list", nnz);
    Kokkos::View<index_t *, MemorySpace> factor_row("factor_row", nnz);
    Kokkos::View<index_t *, MemorySpace> factor_col("factor_col", nnz);
    Kokkos::View<double *, MemorySpace> frac_a("frac_a", n_src);
    Kokkos::View<double *, MemorySpace> frac_b("frac_b", n_dst);
    Kokkos::View<double *, MemorySpace> area_a("area_a", n_src);
    Kokkos::View<double *, MemorySpace> area_b("area_b", n_dst);

    auto h_factor_list = Kokkos::create_mirror_view(factor_list);
    auto h_factor_row = Kokkos::create_mirror_view(factor_row);
    auto h_factor_col = Kokkos::create_mirror_view(factor_col);
    auto h_frac_a = Kokkos::create_mirror_view(frac_a);
    auto h_frac_b = Kokkos::create_mirror_view(frac_b);

    for (std::size_t k = 0; k < nnz; ++k) {
        h_factor_list(k) = weights_vec[k];
        h_factor_row(k) = rows_vec[k];
        h_factor_col(k) = cols_vec[k];
    }
    for (std::size_t i = 0; i < n_src; ++i) h_frac_a(i) = 1.0;
    for (std::size_t j = 0; j < n_dst; ++j) h_frac_b(j) = 1.0;

    Kokkos::deep_copy(factor_list, h_factor_list);
    Kokkos::deep_copy(factor_row, h_factor_row);
    Kokkos::deep_copy(factor_col, h_factor_col);
    Kokkos::deep_copy(frac_a, h_frac_a);
    Kokkos::deep_copy(frac_b, h_frac_b);

    return InterpolationMatrix<MemorySpace>(std::move(factor_list), std::move(factor_row), std::move(factor_col), std::move(frac_a),
                                            std::move(frac_b), std::move(area_a), std::move(area_b), n_src, n_dst);
}

template InterpolationMatrix<Kokkos::HostSpace> generate_bilinear_rect_nonuniform<Kokkos::HostSpace>(
    const topology::UnstructuredMesh<Kokkos::HostSpace> &, const topology::UnstructuredMesh<Kokkos::HostSpace> &, const RegridConfig &,
    const detail::RectilinearGridInfo &);

}  // namespace axis::solver
