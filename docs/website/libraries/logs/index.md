# LOGS

**Distributed logging and operational status**

LOGS provides rank-aware logging and status utilities for MPI applications. It can attach process rank and context to records so operators can trace messages back to the work that produced them.

## What you can do

- Configure a logger with an MPI communicator and set a severity threshold.
- Add scoped context to records and choose output sinks.
- Consolidate repeated messages and use fatal handling for unrecoverable errors.

## Before you begin

Initialize MPI before configuring an MPI communicator. A fatal record can terminate the distributed job, so use it only for unrecoverable conditions.

For prerequisites, build options, and integration details, see the [LOGS build and usage guide](../../generated/logs/index.md).

## Explore the documentation

- [Tutorials](tutorial.md) — Follow a test that checks rank information on emitted records.
- [How-to guides](how-to.md) — Configure rank-aware logging, severity, and context.
- [Explanation](explanation.md) — Understand rank attribution and why consolidation is useful.
- [Reference](reference.md) — Find logger, severity, context, and sink interfaces.

## API

- [Native API reference](../../generated/api/logs/index.md) — generated from public source declarations and comments.
