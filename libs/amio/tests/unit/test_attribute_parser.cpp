#include <cassert>
#include <conf/config.hpp>
#include <stdexcept>
#include <string>

#include "drivers/common/var_attributes.hpp"

using amio::detail::parse_dataset_attributes;
using amio::detail::VarAttributes;

const amio::detail::AttrValue &find_attribute(const VarAttributes &attrs, const std::string &name) {
    for (const auto &item : attrs.items) {
        if (item.first == name) return item.second;
    }
    throw std::runtime_error("attribute not found: " + name);
}

int main() {
    const auto no_variables = conf::Config::from_string("backend: netcdf4\n");
    assert(parse_dataset_attributes(no_variables).per_variable.empty());
    auto config = conf::Config::from_string(R"(
global_attributes:
  provenance.tag: fire-v1
  run_number: 17
variables:
  emissions:
    attributes:
      custom.label: smoke
      custom_count: 7
      units: "1"
      flag_values: {type: i8, values: [-128, 0, 127]}
      numeric_text: {type: text, value: "0012"}
      maximum: {type: u64, value: 18446744073709551615}
      names: {type: string, values: ["first", "second"]}
  "PM2.5":
    attributes:
      label: particulate
)");
    const auto parsed = parse_dataset_attributes(config);
    assert(find_attribute(parsed.global, "provenance.tag").text == "fire-v1");
    const auto &run = find_attribute(parsed.global, "run_number");
    assert(run.is_numeric && run.is_integer && run.number == 17);
    const auto *attrs = parsed.find("emissions");
    assert(attrs != nullptr);
    assert(find_attribute(*attrs, "custom.label").text == "smoke");
    const auto &count = find_attribute(*attrs, "custom_count");
    assert(count.is_numeric && count.is_integer && count.number == 7);
    assert(!find_attribute(*attrs, "units").is_numeric);
    const auto &flags = std::get<std::vector<std::int8_t>>(find_attribute(*attrs, "flag_values").typed);
    assert((flags == std::vector<std::int8_t>{-128, 0, 127}));
    assert(std::get<std::string>(find_attribute(*attrs, "numeric_text").typed) == "0012");
    assert(std::get<std::vector<std::uint64_t>>(find_attribute(*attrs, "maximum").typed)[0] == UINT64_MAX);
    assert((std::get<std::vector<std::string>>(find_attribute(*attrs, "names").typed) == std::vector<std::string>{"first", "second"}));
    assert(parsed.find("PM2.5") != nullptr);
    assert(find_attribute(*parsed.find("PM2.5"), "label").text == "particulate");

    for (const auto *yaml : {"global_attributes: {flags: [1, 2]}", "variables: {v: {attributes: {flags: [1, 2]}}}",
                             "global_attributes: invalid", "variables: {v: {attributes: invalid}}",
                             "global_attributes: {flags: {type: i8, values: [128]}}",
                             "global_attributes: {flags: {type: u8, value: -1}}",
                             "global_attributes: {flags: {type: i8, value: 1.5}}",
                             "global_attributes: {flags: {type: i8, value: 1, values: [2]}}",
                             "global_attributes: {flags: {type: invalid, value: 1}}",
                             "global_attributes: {flags: {type: text, values: [a]}}",
                             "global_attributes: {flags: {type: f32, value: 1e100}}",
                             "global_attributes: {flags: {type: f32, value: 1e-100}}"}) {
        bool rejected = false;
        try {
            const auto invalid = conf::Config::from_string(yaml);
            (void)parse_dataset_attributes(invalid);
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        assert(rejected);
    }
}
