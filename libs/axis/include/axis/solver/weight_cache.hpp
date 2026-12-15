// SPDX-License-Identifier: Apache-2.0
// AXIS — Arbitrary eXgrid Interpolation Solver
// Copyright (c) HELM Project Contributors

#ifndef AXIS_SOLVER_WEIGHT_CACHE_HPP
#define AXIS_SOLVER_WEIGHT_CACHE_HPP

/// @file axis/solver/weight_cache.hpp
/// @brief Minimal binary serialize/deserialize for InterpolationMatrix.
///
/// WeightCache provides a self-describing, architecture-tagged binary format
/// for caching precomputed interpolation weights. The format consists of a
/// 40-byte header followed by contiguous IEEE-754 arrays. No file I/O is
/// performed — the caller owns persistence (HELM Law: AXIS opens no files).
///
/// Binary layout (40-byte header):
///   [magic:4][version:4][endian:1][flags:1][pad:6][n_src:8][n_dst:8][nnz:8]
///
/// Body arrays (contiguous after header):
///   factor_list[nnz×8]
///   factor_row[nnz×sizeof(index_t)]
///   factor_col[nnz×sizeof(index_t)]
///   frac_a[n_src×8]
///   frac_b[n_dst×8]
///   area_a[n_src×8]
///   area_b[n_dst×8]
///
/// Version 1 uses the base arrays and zero flags. Version 2 appends:
///   neighbor_count, control_count (uint64_t each)
///   moments[nnz][2] (double pairs in original COO order)
///   neighbor_offsets[n_src+1], neighbors[neighbor_count] (index_t)
///   gradient_coefficients[neighbor_count][2] (double pairs)
///   control_offsets[n_src+1] (index_t)
///   control_points[control_count][2] (double pairs)
/// Version 2 flag bits 0 and 1 record the limiter and CSR state, respectively.
///
/// Header-only (template) since it is parameterized on MemorySpace.
/// Uses Kokkos mirror views to transfer device data to/from host buffers.

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <axis/solver/interpolation_matrix.hpp>
#include <axis/types.hpp>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace axis::solver {

/// Stateless utility for serializing/deserializing InterpolationMatrix to/from
/// a self-describing binary blob. Accepts raw void* buffers — no file I/O.
struct WeightCache {
    /// Format version. Incremented on incompatible layout changes.
    static constexpr uint32_t FORMAT_VERSION = 2;
    static constexpr uint32_t LEGACY_FORMAT_VERSION = 1;

    /// Native-endian magic number identifying an AXIS weight cache blob.
    static constexpr uint32_t MAGIC = 0x43574841;

    /// Endianness tag values.
    static constexpr uint8_t ENDIAN_LITTLE = 0x01;
    static constexpr uint8_t ENDIAN_BIG = 0x02;

    /// Header size in bytes (40 bytes total).
    static constexpr std::size_t HEADER_SIZE = 40;

    // ─────────────────────────────────────────────────────────────────────────
    // serialize
    // ─────────────────────────────────────────────────────────────────────────

    /// Serialize an InterpolationMatrix into a binary blob.
    ///
    /// If buf is nullptr, returns the required buffer size without writing.
    /// Otherwise writes the header and array data into buf and returns bytes
    /// written.
    ///
    /// @tparam MS Kokkos MemorySpace of the source InterpolationMatrix
    /// @param m        The interpolation matrix to serialize
    /// @param buf      Destination buffer (nullptr to query size)
    /// @param buf_size Size of the destination buffer in bytes
    /// @return         Bytes written (or required size if buf == nullptr)
    ///
    /// @throws std::runtime_error if buf is non-null but buf_size is too small
    template <class MS>
    static std::size_t serialize(const InterpolationMatrix<MS> &m, void *buf, std::size_t buf_size) {
        const std::size_t n_src = m.n_src();
        const std::size_t n_dst = m.n_dst();
        const std::size_t nnz = m.nnz();

        const auto &linear = m.linear_reconstruction();
        const auto neighbor_count = linear.neighbors.extent(0);
        const auto control_count = linear.control_points.extent(0);
        if (m.factor_row_view().extent(0) != nnz || m.factor_col_view().extent(0) != nnz || m.frac_a_view().extent(0) != n_src ||
            m.area_a_view().extent(0) != n_src || m.frac_b_view().extent(0) != n_dst || m.area_b_view().extent(0) != n_dst)
            throw std::runtime_error("axis::solver::WeightCache::serialize: base array extent mismatch");

        std::size_t available = std::numeric_limits<std::size_t>::max() - HEADER_SIZE;
        consume_base(available, n_src, n_dst, nnz);
        if (linear.enabled) {
            consume(available, 2, sizeof(uint64_t));
            consume_linear(available, n_src, nnz, neighbor_count, control_count);
            if (linear.moments.extent(0) != nnz || linear.neighbor_offsets.extent(0) != n_src + 1 ||
                linear.gradient_coefficients.extent(0) != neighbor_count || linear.control_offsets.extent(0) != n_src + 1)
                throw std::runtime_error("axis::solver::WeightCache::serialize: linear array extent mismatch");
        }
        const auto required = std::numeric_limits<std::size_t>::max() - available;

        if (buf == nullptr) return required;
        if (buf_size < required) {
            throw std::runtime_error("axis::solver::WeightCache::serialize: buf_size (" + std::to_string(buf_size) + ") < required (" +
                                     std::to_string(required) + ")");
        }

        auto *dst = static_cast<uint8_t *>(buf);
        const uint8_t flags = linear.enabled ? (linear.limited ? FLAG_LIMITED : 0) | (m.is_csr() ? FLAG_CSR : 0) : 0;
        write_header(dst, n_src, n_dst, nnz, linear.enabled ? FORMAT_VERSION : LEGACY_FORMAT_VERSION, flags);
        dst += HEADER_SIZE;

        write_vector(dst, m.factor_list_view());
        write_vector(dst, m.factor_row_view());
        write_vector(dst, m.factor_col_view());
        write_vector(dst, m.frac_a_view());
        write_vector(dst, m.frac_b_view());
        write_vector(dst, m.area_a_view());
        write_vector(dst, m.area_b_view());

        if (linear.enabled) {
            write_value(dst, static_cast<uint64_t>(neighbor_count));
            write_value(dst, static_cast<uint64_t>(control_count));
            write_pairs(dst, linear.moments);
            write_vector(dst, linear.neighbor_offsets);
            write_vector(dst, linear.neighbors);
            write_pairs(dst, linear.gradient_coefficients);
            write_vector(dst, linear.control_offsets);
            write_pairs(dst, linear.control_points);
        }
        return required;
    }

    // ─────────────────────────────────────────────────────────────────────────
    // deserialize
    // ─────────────────────────────────────────────────────────────────────────

    /// Deserialize a binary blob into an InterpolationMatrix.
    ///
    /// Validates the magic, format version, endianness, and total blob size
    /// before constructing the matrix. Throws std::runtime_error on any
    /// validation failure.
    ///
    /// @tparam MS Kokkos MemorySpace for the resulting InterpolationMatrix
    /// @param buf      Source buffer containing the serialized blob
    /// @param buf_size Size of the source buffer in bytes
    /// @return         Reconstructed InterpolationMatrix in the target MemorySpace
    ///
    /// @throws std::runtime_error if magic, version, endianness, or size mismatch
    template <class MS>
    static InterpolationMatrix<MS> deserialize(const void *buf, std::size_t buf_size) {
        if (buf == nullptr) {
            throw std::runtime_error("axis::solver::WeightCache::deserialize: buf is nullptr");
        }

        if (buf_size < HEADER_SIZE) {
            throw std::runtime_error("axis::solver::WeightCache::deserialize: buf_size (" + std::to_string(buf_size) +
                                     ") < minimum header size (40)");
        }

        const auto *src = static_cast<const uint8_t *>(buf);

        // ── Read and validate header ─────────────────────────────────────────
        const auto magic = read_value<uint32_t>(src);
        const auto version = read_value<uint32_t>(src);
        const uint8_t endian = src[0];
        const uint8_t flags = src[1];
        const bool reserved_bytes_set = std::any_of(src + 2, src + 8, [](uint8_t b) { return b != 0; });
        src += 8;  // endian(1) + flags(1) + pad(6)
        const auto n_src = read_value<uint64_t>(src);
        const auto n_dst = read_value<uint64_t>(src);
        const auto nnz = read_value<uint64_t>(src);

        // Validate magic
        if (magic != MAGIC) {
            throw std::runtime_error(
                "axis::solver::WeightCache::deserialize: invalid magic bytes "
                "(expected 0x" +
                to_hex(MAGIC) + ", got 0x" + to_hex(magic) + ")");
        }

        const bool linear = version == FORMAT_VERSION;
        if (!linear && version != LEGACY_FORMAT_VERSION)
            throw std::runtime_error("axis::solver::WeightCache::deserialize: unsupported format version " + std::to_string(version));
        if (linear && ((flags & ~(FLAG_LIMITED | FLAG_CSR)) != 0 || reserved_bytes_set))
            throw std::runtime_error("axis::solver::WeightCache::deserialize: unsupported header flags");

        // Validate endianness matches native
        const uint8_t native_endian = detect_native_endian();
        if (endian != native_endian) {
            throw std::runtime_error(
                "axis::solver::WeightCache::deserialize: endianness mismatch "
                "(blob is " +
                endian_name(endian) + ", native is " + endian_name(native_endian) + ")");
        }

        std::size_t remaining = buf_size - HEADER_SIZE;
        consume_base(remaining, n_src, n_dst, nnz);
        uint64_t neighbor_count = 0, control_count = 0;
        if (linear) {
            const auto *extension = static_cast<const uint8_t *>(buf) + (buf_size - remaining);
            consume(remaining, 2, sizeof(uint64_t));
            neighbor_count = read_value<uint64_t>(extension);
            control_count = read_value<uint64_t>(extension);
            consume_linear(remaining, n_src, nnz, neighbor_count, control_count);
            if (remaining != 0) throw_size_mismatch();
        }

        auto h_factor_list = read_vector<double>(src, "factor_list", nnz);
        auto h_factor_row = read_vector<index_t>(src, "factor_row", nnz);
        auto h_factor_col = read_vector<index_t>(src, "factor_col", nnz);
        auto h_frac_a = read_vector<double>(src, "frac_a", n_src);
        auto h_frac_b = read_vector<double>(src, "frac_b", n_dst);
        auto h_area_a = read_vector<double>(src, "area_a", n_src);
        auto h_area_b = read_vector<double>(src, "area_b", n_dst);

        validate_coo_indices(h_factor_row, n_dst, "COO row index is outside the destination extent");
        validate_coo_indices(h_factor_col, n_src, "COO column index is outside the source extent");
        InterpolationMatrix<MS> matrix(to_memory<MS>(h_factor_list), to_memory<MS>(h_factor_row), to_memory<MS>(h_factor_col),
                                       to_memory<MS>(h_frac_a), to_memory<MS>(h_frac_b), to_memory<MS>(h_area_a), to_memory<MS>(h_area_b),
                                       static_cast<std::size_t>(n_src), static_cast<std::size_t>(n_dst));

        if (linear) {
            src += 2 * sizeof(uint64_t);
            auto moments = read_pairs<MS>(src, "linear_moments", nnz);
            auto offsets = read_vector<index_t>(src, "linear_neighbor_offsets", n_src + 1);
            auto neighbors = read_vector<index_t>(src, "linear_neighbors", neighbor_count);
            auto coefficients = read_pairs<MS>(src, "linear_coefficients", neighbor_count);
            auto controls = read_vector<index_t>(src, "linear_control_offsets", n_src + 1);
            auto points = read_pairs<MS>(src, "linear_control_points", control_count);
            validate_offsets(offsets, neighbor_count);
            validate_indices(neighbors, n_src);
            validate_offsets(controls, control_count);

            LinearReconstruction<MS> data;
            data.enabled = true;
            data.limited = (flags & FLAG_LIMITED) != 0;
            data.moments = std::move(moments);
            data.neighbor_offsets = to_memory<MS>(offsets);
            data.neighbors = to_memory<MS>(neighbors);
            data.gradient_coefficients = std::move(coefficients);
            data.control_offsets = to_memory<MS>(controls);
            data.control_points = std::move(points);
            matrix.set_linear_reconstruction(std::move(data));
            if (flags & FLAG_CSR) matrix.to_csr();
        }
        return matrix;
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Utility: compute required blob size from dimensions
    // ─────────────────────────────────────────────────────────────────────────

    /// Compute the version 1 blob size for given matrix dimensions.
    static constexpr std::size_t compute_blob_size(std::size_t n_src, std::size_t n_dst, std::size_t nnz) noexcept {
        return HEADER_SIZE + nnz * sizeof(double)  // factor_list
               + nnz * sizeof(index_t)             // factor_row
               + nnz * sizeof(index_t)             // factor_col
               + n_src * sizeof(double)            // frac_a
               + n_dst * sizeof(double)            // frac_b
               + n_src * sizeof(double)            // area_a
               + n_dst * sizeof(double);           // area_b
    }

   private:
    static constexpr uint8_t FLAG_LIMITED = 0x01;
    static constexpr uint8_t FLAG_CSR = 0x02;

    [[noreturn]] static void throw_size_mismatch() {
        throw std::runtime_error("axis::solver::WeightCache: blob size mismatch");
    }

    // Check the count against the remaining byte budget before multiplying.
    static void consume(std::size_t &remaining, uint64_t count, std::size_t element_bytes) {
        if (count > remaining / element_bytes) throw_size_mismatch();
        remaining -= static_cast<std::size_t>(count) * element_bytes;
    }

    static void consume_base(std::size_t &remaining, uint64_t n_src, uint64_t n_dst, uint64_t nnz) {
        consume(remaining, nnz, sizeof(double) + 2 * sizeof(index_t));
        consume(remaining, n_src, 2 * sizeof(double));
        consume(remaining, n_dst, 2 * sizeof(double));
    }

    static void consume_linear(std::size_t &remaining, uint64_t n_src, uint64_t nnz, uint64_t neighbors, uint64_t controls) {
        constexpr auto max_index = static_cast<uint64_t>(std::numeric_limits<index_t>::max());
        if (neighbors > max_index || controls > max_index) throw_size_mismatch();
        consume(remaining, nnz, 2 * sizeof(double));
        consume(remaining, n_src + 1, 2 * sizeof(index_t));
        consume(remaining, neighbors, sizeof(index_t) + 2 * sizeof(double));
        consume(remaining, controls, 2 * sizeof(double));
    }

    template <class T>
    static void write_value(uint8_t *&dst, const T &value) noexcept {
        std::memcpy(dst, &value, sizeof(T));
        dst += sizeof(T);
    }

    template <class T>
    static T read_value(const uint8_t *&src) noexcept {
        T value;
        std::memcpy(&value, src, sizeof(T));
        src += sizeof(T);
        return value;
    }

    template <class View>
    static void write_vector(uint8_t *&dst, const View &view) {
        if (view.extent(0) == 0) return;
        auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, view);
        const auto bytes = host.extent(0) * sizeof(typename View::value_type);
        std::memcpy(dst, host.data(), bytes);
        dst += bytes;
    }

    template <class T>
    static Kokkos::View<T *, Kokkos::HostSpace> read_vector(const uint8_t *&src, const char *label, std::size_t count) {
        Kokkos::View<T *, Kokkos::HostSpace> host(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)), count);
        if (count != 0) {
            const auto bytes = count * sizeof(T);
            std::memcpy(host.data(), src, bytes);
            src += bytes;
        }
        return host;
    }

    template <class MS, class View>
    static auto to_memory(const View &host) {
        using TargetView = Kokkos::View<typename View::data_type, MS>;
        TargetView target(Kokkos::view_alloc(Kokkos::WithoutInitializing, host.label()), host.extent(0));
        Kokkos::deep_copy(target, host);
        return target;
    }

    // Store interleaved pairs independent of the Kokkos memory space's layout.
    template <class View>
    static void write_pairs(uint8_t *&dst, const View &view) {
        auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, view);
        for (std::size_t i = 0; i < host.extent(0); ++i)
            for (int d = 0; d < 2; ++d) write_value(dst, host(i, d));
    }

    template <class MS>
    static Kokkos::View<double *[2], MS> read_pairs(const uint8_t *&src, const char *label, std::size_t count) {
        Kokkos::View<double *[2], MS> target(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)), count);
        auto host = Kokkos::create_mirror_view(target);
        for (std::size_t i = 0; i < count; ++i)
            for (int d = 0; d < 2; ++d) {
                std::memcpy(&host(i, d), src, sizeof(double));
                src += sizeof(double);
            }
        Kokkos::deep_copy(target, host);
        return target;
    }

    static void validate_indices(const Kokkos::View<index_t *, Kokkos::HostSpace> &indices, uint64_t extent) {
        for (std::size_t i = 0; i < indices.extent(0); ++i)
            if (indices(i) < 0 || static_cast<uint64_t>(indices(i)) >= extent)
                throw std::runtime_error("axis::solver::WeightCache::deserialize: index out of range");
    }

    static void validate_coo_indices(const Kokkos::View<index_t *, Kokkos::HostSpace> &indices, uint64_t extent, const char *message) {
        for (std::size_t i = 0; i < indices.extent(0); ++i)
            if (indices(i) < 0 || static_cast<uint64_t>(indices(i)) >= extent) throw std::invalid_argument(message);
    }

    static void validate_offsets(const Kokkos::View<index_t *, Kokkos::HostSpace> &offsets, uint64_t count) {
        if (offsets(0) != 0 || offsets(offsets.extent(0) - 1) != static_cast<index_t>(count))
            throw std::runtime_error("axis::solver::WeightCache::deserialize: invalid offset endpoints");
        for (std::size_t i = 1; i < offsets.extent(0); ++i)
            if (offsets(i) < offsets(i - 1)) throw std::runtime_error("axis::solver::WeightCache::deserialize: descending offsets");
    }

    /// Detect native endianness at runtime.
    static uint8_t detect_native_endian() noexcept {
        const uint32_t probe = 1;
        const auto *bytes = reinterpret_cast<const uint8_t *>(&probe);
        return (bytes[0] == 1) ? ENDIAN_LITTLE : ENDIAN_BIG;
    }

    /// Write the 40-byte header to the buffer.
    static void write_header(uint8_t *dst, std::size_t n_src, std::size_t n_dst, std::size_t nnz, uint32_t version, uint8_t flags) noexcept {
        write_value(dst, MAGIC);
        write_value(dst, version);
        *dst++ = detect_native_endian();
        *dst++ = flags;
        std::memset(dst, 0, 6);
        dst += 6;
        write_value(dst, static_cast<uint64_t>(n_src));
        write_value(dst, static_cast<uint64_t>(n_dst));
        write_value(dst, static_cast<uint64_t>(nnz));
    }

    /// Convert a uint32_t to hex string (for error messages).
    static std::string to_hex(uint32_t val) {
        static constexpr char digits[] = "0123456789ABCDEF";
        std::string result(8, '0');
        for (int i = 7; i >= 0; --i) {
            result[static_cast<std::size_t>(i)] = digits[val & 0xF];
            val >>= 4;
        }
        return result;
    }

    /// Return human-readable endianness name.
    static std::string endian_name(uint8_t e) {
        switch (e) {
            case ENDIAN_LITTLE:
                return "little-endian";
            case ENDIAN_BIG:
                return "big-endian";
            default:
                return "unknown(0x" + to_hex(static_cast<uint32_t>(e)) + ")";
        }
    }
};

}  // namespace axis::solver

#endif  // AXIS_SOLVER_WEIGHT_CACHE_HPP
