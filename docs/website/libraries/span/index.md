# SPAN

**Field views and memory coordination**

SPAN wraps caller-owned field memory in views and provides tools for tracking host/device coherency and coordinating buffered access. It is intended for data crossing the Fortran and C++ boundary.

## What you can do

- Construct non-owning field views with explicit rank and extents.
- Track whether host or device data needs synchronization.
- Use triple buffering where concurrent producers and consumers need separate buffers.

## Before you begin

A view does not own its backing allocation. Keep the owner alive and use the appropriate synchronization before reading a copy modified elsewhere.

For prerequisites, build options, and integration details, see the [SPAN build and integration guide](../../generated/span/index.md).

## Explore the documentation

- [Tutorials](tutorial.md) — Wrap a host buffer and inspect validity, pointer, and extents.
- [How-to guides](how-to.md) — Construct and check a field view before use.
- [Explanation](explanation.md) — Understand ownership, coherency, and buffering as distinct concerns.
- [Reference](reference.md) — Find `FieldView`, coherency states, and buffer interfaces.

## API

- [Native API reference](../../generated/api/span/index.md) — generated from public source declarations and comments.
