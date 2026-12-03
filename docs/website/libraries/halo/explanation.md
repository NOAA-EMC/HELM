# HALO: MPI communication and halo exchanges

A halo exchange transfers boundary data between neighboring MPI ranks. HALO separates the exchange plan from repeated execution so topology and geometry can be reused. Memory location, MPI support, layout, and boundary conditions affect which exchange path is appropriate.

## Where to go next

The [tutorial](tutorial.md) provides a guided introduction. Use the [how-to guide](how-to.md) for a concrete task and the [reference](reference.md) to look up interfaces. The [Library guide](../../generated/halo/index.md) describes the broader feature set and build requirements.
