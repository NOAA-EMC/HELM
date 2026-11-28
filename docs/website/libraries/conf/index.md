# CONF

**Configuration parsing**

CONF provides typed access to YAML configuration through C++ objects, with a Fortran interoperability layer. A configuration object provides access to values in its parsed tree.

## What you can do

- Load configuration and inspect scalar, sequence, and map nodes.
- Convert scalar values using methods such as `as_int()` or non-throwing `try_int()`.
- Access configuration from Fortran when the interoperability layer is enabled.

## Before you begin

Keep the owning configuration alive while using its values. Handle missing paths and conversion errors according to your application’s configuration policy.

For prerequisites, build options, and integration details, see the [CONF build and integration guide](../../generated/conf/index.md).

## Explore the documentation

- [Tutorials](tutorial.md) — Trace a YAML fixture from parsing to typed value access.
- [How-to guides](how-to.md) — Read a typed value and distinguish missing keys from invalid values.
- [Explanation](explanation.md) — Understand configuration ownership, node types, and conversion.
- [Reference](reference.md) — Find `conf::Config`, `conf::Value`, error types, and the Fortran interface.

## API

- [Native API reference](../../generated/api/conf/index.md) — generated from public source declarations and comments.
