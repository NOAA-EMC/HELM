# DAGR: Graph orchestration

DAGR describes orchestration as a directed acyclic graph. Configuration describes stages and dependencies; the event loop and completion tokens coordinate their execution. The computational work belongs to the components invoked by the graph, so graph order and component behavior need separate validation.

## Where to go next

The [tutorial](tutorial.md) walks through an existing test. Use the [how-to guide](how-to.md) for a concrete task and the [reference](reference.md) to look up interfaces. The [Library guide](../../generated/dagr/index.md) describes the broader feature set and build requirements.
