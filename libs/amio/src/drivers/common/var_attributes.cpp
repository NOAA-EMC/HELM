// var_attributes.cpp -- implementation of the CF/UGRID attribute model.
//
// See var_attributes.hpp for the contract.  The manifest parsing uses
// HELM::CONF's typed accessors and dotted-path API to walk the
// configuration tree.

#include "drivers/common/var_attributes.hpp"

#include <cctype>
#include <charconv>
#include <cerrno>
#include <cmath>
#include <conf/config.hpp>
#include <conf/value.hpp>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace amio::detail {

// ---------------------------------------------------------------
// parse_attr_value -- detect numeric literals; keep original text.
// ---------------------------------------------------------------

AttrValue parse_attr_value(const std::string &raw) {
    AttrValue v;
    v.text = raw;
    v.is_numeric = false;
    v.is_integer = false;

    if (raw.empty()) {
        return v;
    }

    // Attempt a full-string numeric parse via std::strtod.  Only treat
    // the value as numeric when the entire (trimmed) string is consumed.
    const char *begin = raw.c_str();
    char *end = nullptr;
    errno = 0;
    double d = std::strtod(begin, &end);

    // Skip trailing whitespace after the parsed number.
    while (end != nullptr && *end != '\0' && std::isspace(static_cast<unsigned char>(*end))) {
        ++end;
    }

    if (end != nullptr && *end == '\0' && end != begin) {
        if (errno == ERANGE) throw std::runtime_error("numeric attribute out of range: " + raw);
        v.is_numeric = true;
        v.number = d;
        // Integer iff no decimal point / exponent appears in the text.
        v.is_integer = raw.find('.') == std::string::npos && raw.find('e') == std::string::npos && raw.find('E') == std::string::npos;
    }

    return v;
}

namespace {

template <typename T>
T parse_typed_number(const conf::Value &value) {
    if (value.kind() != conf::Node_Kind::Scalar) throw std::runtime_error("typed attribute elements must be scalars");
    const std::string text = value.as_string();
    if constexpr (std::is_integral_v<T>) {
        using Wide = std::conditional_t<std::is_signed_v<T>, std::int64_t, std::uint64_t>;
        Wide n{};
        const auto result = std::from_chars(text.data(), text.data() + text.size(), n);
        if (result.ec != std::errc{} || result.ptr != text.data() + text.size() ||
            n < static_cast<Wide>(std::numeric_limits<T>::min()) || n > static_cast<Wide>(std::numeric_limits<T>::max()))
            throw std::runtime_error("invalid or out-of-range typed integer attribute: " + text);
        return static_cast<T>(n);
    } else {
        char *end = nullptr;
        errno = 0;
        const double n = std::strtod(text.c_str(), &end);
        if (end == text.c_str() || *end != '\0' || errno == ERANGE ||
            (std::isfinite(n) && std::abs(n) > std::numeric_limits<T>::max()))
            throw std::runtime_error("invalid or out-of-range typed floating attribute: " + text);
        const auto converted = static_cast<T>(n);
        if (n != 0 && converted == 0) throw std::runtime_error("typed floating attribute underflows: " + text);
        return converted;
    }
}

template <typename T>
std::vector<T> parse_typed_numbers(const conf::Value &value, bool sequence) {
    std::vector<T> values;
    if (sequence) {
        if (value.kind() != conf::Node_Kind::Sequence) throw std::runtime_error("typed attribute values must be a sequence");
        values.reserve(value.size());
        for (std::size_t i = 0; i < value.size(); ++i) values.push_back(parse_typed_number<T>(value[i]));
    } else {
        values.push_back(parse_typed_number<T>(value));
    }
    return values;
}

AttrValue parse_attribute(const conf::Value &node, const std::string &name, bool variable) {
    if (node.kind() == conf::Node_Kind::Scalar) {
        if (variable && name == "units") {
            AttrValue value;
            value.text = node.as_string();
            return value;
        }
        return parse_attr_value(node.as_string());
    }
    if (node.kind() != conf::Node_Kind::Map) throw std::runtime_error("attribute '" + name + "' must be a scalar or typed map");
    for (const auto &key : node.keys()) {
        if (key != "type" && key != "value" && key != "values") throw std::runtime_error("unknown typed attribute field: " + key);
    }
    const auto type_node = node["type"];
    const auto scalar = node["value"];
    const auto vector = node["values"];
    if (type_node.kind() != conf::Node_Kind::Scalar || scalar.is_defined() == vector.is_defined())
        throw std::runtime_error("typed attribute '" + name + "' requires type and exactly one of value or values");
    const std::string type = type_node.as_string();
    const bool sequence = vector.is_defined();
    const auto value = sequence ? vector : scalar;
    AttrValue out;
    if (type == "text") {
        if (sequence || value.kind() != conf::Node_Kind::Scalar) throw std::runtime_error("text attribute requires a scalar value");
        out.typed = value.as_string();
    } else if (type == "string") {
        std::vector<std::string> strings;
        if (sequence) {
            if (value.kind() != conf::Node_Kind::Sequence) throw std::runtime_error("string attribute values must be a sequence");
            strings.reserve(value.size());
            for (std::size_t i = 0; i < value.size(); ++i) {
                if (value[i].kind() != conf::Node_Kind::Scalar) throw std::runtime_error("string attribute elements must be scalars");
                strings.push_back(value[i].as_string());
            }
        } else {
            if (value.kind() != conf::Node_Kind::Scalar) throw std::runtime_error("string attribute value must be a scalar");
            strings.push_back(value.as_string());
        }
        out.typed = std::move(strings);
    } else if (type == "i8") out.typed = parse_typed_numbers<std::int8_t>(value, sequence);
    else if (type == "i16") out.typed = parse_typed_numbers<std::int16_t>(value, sequence);
    else if (type == "i32") out.typed = parse_typed_numbers<std::int32_t>(value, sequence);
    else if (type == "i64") out.typed = parse_typed_numbers<std::int64_t>(value, sequence);
    else if (type == "u8") out.typed = parse_typed_numbers<std::uint8_t>(value, sequence);
    else if (type == "u16") out.typed = parse_typed_numbers<std::uint16_t>(value, sequence);
    else if (type == "u32") out.typed = parse_typed_numbers<std::uint32_t>(value, sequence);
    else if (type == "u64") out.typed = parse_typed_numbers<std::uint64_t>(value, sequence);
    else if (type == "f32") out.typed = parse_typed_numbers<float>(value, sequence);
    else if (type == "f64") out.typed = parse_typed_numbers<double>(value, sequence);
    else throw std::runtime_error("unsupported typed attribute type: " + type);
    return out;
}

// Detect a UGRID role in a variable's attribute set.
bool has_ugrid_role(const VarAttributes &attrs) {
    for (const auto &kv : attrs.items) {
        if (kv.first == "cf_role" || kv.first == "topology_dimension" || kv.first == "mesh_topology") {
            return true;
        }
    }
    return false;
}

}  // namespace

DatasetAttributes parse_dataset_attributes(const conf::Config &config) {
    DatasetAttributes out;

    if (config.has("global_attributes")) {
        const auto globals = config.at("global_attributes");
        if (globals.kind() != conf::Node_Kind::Map) {
            throw std::runtime_error("global_attributes must be a map");
        }
        for (const auto &key : globals.keys()) {
            out.global.set(key, parse_attribute(globals[key], key, false));
        }
    }

    // Per-variable attributes: enumerate the `variables` map directly. The
    // manifest is the source of truth for which variables exist, so its keys
    // are the variable names. A `variable_names` string list is also honoured
    // when present, so a manifest that cannot be introspected as a map still
    // works.
    const auto variables = config.has("variables") ? config.at("variables") : conf::Value(nullptr);
    const bool variable_map = variables.kind() == conf::Node_Kind::Map;
    std::vector<std::string> var_names;
    if (variable_map) {
        var_names = variables.keys();
    } else if (config.has("variable_names")) {
        var_names = config.get_string_list("variable_names");
    }

    for (const std::string &var_name : var_names) {
        std::string prefix = "variables." + var_name + ".attributes";
        const auto attributes = variable_map ? variables[var_name]["attributes"] : (config.has(prefix) ? config.at(prefix) : conf::Value(nullptr));
        if (!attributes.is_defined()) continue;
        VarAttributes attrs;
        if (attributes.kind() != conf::Node_Kind::Map) {
            throw std::runtime_error(prefix + " must be a map");
        }
        for (const auto &key : attributes.keys()) {
            attrs.set(key, parse_attribute(attributes[key], key, true));
        }
        if (has_ugrid_role(attrs)) {
            out.uses_ugrid = true;
        }
        if (!attrs.empty()) {
            out.per_variable.emplace(var_name, std::move(attrs));
        }
    }

    // Resolve the Conventions string: explicit manifest value wins;
    // otherwise default to CF, upgraded to CF+UGRID when a mesh role
    // was declared.
    if (config.has("conventions")) {
        out.conventions = config.get_or<std::string>("conventions", kDefaultCFConventions);
    } else {
        out.conventions = out.uses_ugrid ? kDefaultCFUGRIDConventions : kDefaultCFConventions;
    }

    return out;
}

}  // namespace amio::detail
