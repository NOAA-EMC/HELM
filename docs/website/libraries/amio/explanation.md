# AMIO: Asynchronous multidimensional I/O

Asynchronous writes stage data before background serialization. A dataset and its operations have lifetimes that callers must manage; flush and close at the appropriate boundary. Backends have different dependencies and capabilities, so select them based on the installed build and the target format.

## Where to go next

The [tutorial](tutorial.md) provides a guided introduction. Use the [how-to guide](how-to.md) for a concrete task and the [reference](reference.md) to look up interfaces. The [Library guide](../../generated/amio/index.md) describes the broader feature set and build requirements.
