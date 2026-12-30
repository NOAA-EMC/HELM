#ifndef AMIO_SRC_DRIVERS_COMMON_NETCDF_ATTRIBUTES_HPP
#define AMIO_SRC_DRIVERS_COMMON_NETCDF_ATTRIBUTES_HPP

#include <netcdf.h>

#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <variant>

#include "drivers/common/var_attributes.hpp"

namespace amio::detail {

template <typename T>
T checked_legacy_attribute_integer(const AttrValue &attribute) {
    static_assert(std::is_signed_v<T>);
    if (attribute.is_integer) {
        char *end = nullptr;
        errno = 0;
        const auto integer = std::strtoll(attribute.text.c_str(), &end, 10);
        while (*end && std::isspace(static_cast<unsigned char>(*end))) ++end;
        if (errno == ERANGE || end == attribute.text.c_str() || *end != '\0' || integer < std::numeric_limits<T>::min() ||
            integer > std::numeric_limits<T>::max())
            throw std::runtime_error("invalid integer attribute: " + attribute.text);
        return static_cast<T>(integer);
    }
    const long double value = attribute.number;
    const long double limit = std::ldexp(1.0L, std::numeric_limits<T>::digits);
    if (!std::isfinite(value) || value < -limit || value >= limit)
        throw std::runtime_error("integer attribute out of range: " + attribute.text);
    return static_cast<T>(value);
}

inline bool write_typed_netcdf_attribute(int ncid, int varid, const std::string &name, const AttrValue &attribute, int variable_type) {
    if (std::holds_alternative<std::monostate>(attribute.typed)) return false;
    std::visit(
        [&](const auto &value) {
            using Value = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<Value, std::vector<std::string>>) {
                if (name == "_FillValue" && varid != NC_GLOBAL)
                    throw std::runtime_error("_FillValue must have one element of the variable's type");
                std::vector<const char *> strings;
                strings.reserve(value.size());
                for (const auto &item : value) {
                    if (item.find('\0') != std::string::npos) throw std::runtime_error("NetCDF string attribute contains a NUL byte");
                    strings.push_back(item.c_str());
                }
                const int status = nc_put_att_string(ncid, varid, name.c_str(), strings.size(), strings.data());
                if (status != NC_NOERR)
                    throw std::runtime_error("NetCDF error writing attribute '" + name + "': " + nc_strerror(status));
            } else if constexpr (!std::is_same_v<Value, std::monostate>) {
                int type = NC_NAT;
                if constexpr (std::is_same_v<Value, std::string>) type = NC_CHAR;
                else if constexpr (std::is_same_v<Value, std::vector<std::int8_t>>) type = NC_BYTE;
                else if constexpr (std::is_same_v<Value, std::vector<std::int16_t>>) type = NC_SHORT;
                else if constexpr (std::is_same_v<Value, std::vector<std::int32_t>>) type = NC_INT;
                else if constexpr (std::is_same_v<Value, std::vector<std::int64_t>>) type = NC_INT64;
                else if constexpr (std::is_same_v<Value, std::vector<std::uint8_t>>) type = NC_UBYTE;
                else if constexpr (std::is_same_v<Value, std::vector<std::uint16_t>>) type = NC_USHORT;
                else if constexpr (std::is_same_v<Value, std::vector<std::uint32_t>>) type = NC_UINT;
                else if constexpr (std::is_same_v<Value, std::vector<std::uint64_t>>) type = NC_UINT64;
                else if constexpr (std::is_same_v<Value, std::vector<float>>) type = NC_FLOAT;
                else if constexpr (std::is_same_v<Value, std::vector<double>>) type = NC_DOUBLE;
                if (name == "_FillValue" && varid != NC_GLOBAL && (type != variable_type || value.size() != 1))
                    throw std::runtime_error("_FillValue must have one element of the variable's type");
                const int status = nc_put_att(ncid, varid, name.c_str(), type, value.size(), value.data());
                if (status != NC_NOERR)
                    throw std::runtime_error("NetCDF error writing attribute '" + name + "': " + nc_strerror(status));
            }
        },
        attribute.typed);
    return true;
}

}  // namespace amio::detail

#endif
