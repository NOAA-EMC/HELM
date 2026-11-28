# SPAN: Field views and synchronization

SPAN wraps existing field memory instead of owning the field data. The owner must keep that memory alive while a view is used. Host/device coherency and buffering address different concerns: synchronization tracks copies, while buffering protects data during concurrent use.

## Where to go next

The [tutorial](tutorial.md) walks through an existing test. Use the [how-to guide](how-to.md) for a concrete task and the [reference](reference.md) to look up interfaces. The [Library guide](../../generated/span/index.md) describes the broader feature set and build requirements.
