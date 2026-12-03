# DAGR

**Directed acyclic graph orchestration**

DAGR represents a processing pipeline as tasks and dependencies. It parses pipeline configuration and coordinates work through an event loop, leaving the underlying computation to the components invoked by the pipeline.

## What you can do

- Describe streams, tasks, and dependencies in pipeline configuration.
- Parse and validate configuration before executing a pipeline.
- Coordinate task execution using dependency and completion information.

## Before you begin

A configuration that parses successfully is not by itself proof that data paths, runtime dependencies, or the full pipeline will work in a deployment.

For prerequisites, build options, and integration details, see the [DAGR build and integration guide](../../generated/dagr/index.md).

## Explore the documentation

- [Tutorials](tutorial.md) — Inspect a minimal pipeline configuration and its parser test.
- [How-to guides](how-to.md) — Validate a configuration and diagnose rejected stream settings.
- [Explanation](explanation.md) — Understand how task dependencies relate to execution and component work.
- [Reference](reference.md) — Find pipeline configuration, orchestration interfaces, and build options.

## API

- [Native API reference](../../generated/api/dagr/index.md) — generated from public source declarations and comments.
