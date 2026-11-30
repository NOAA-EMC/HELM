# BLEND: Array blending kernels

BLEND operates on arrays and a supplied blend fraction. Linear blending combines both inputs; step blending selects an input around the midpoint. The kernels do not determine time or grid coordinates, so callers must calculate the fraction and provide suitable views.

## Where to go next

The [tutorial](tutorial.md) provides a guided introduction. Use the [how-to guide](how-to.md) for a concrete task and the [reference](reference.md) to look up interfaces. The [Library guide](../../generated/blend/index.md) describes the broader feature set and build requirements.
