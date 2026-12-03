# TICK

**Time and calendar management**

TICK provides fixed-point time primitives for Earth-system models. It separates a duration from a time point and provides calendar, alarm, and synchronization utilities.

## What you can do

- Represent durations and time points using integer nanoseconds.
- Work with Gregorian, NoLeap, and 360-day calendar engines.
- Use interval or absolute alarms, synchronization periods, and time windows.

## Before you begin

Integer nanoseconds avoid floating-point accumulation for representable values, but the integer range is finite. Choose the calendar appropriate to the model and handle overflow.

For prerequisites, build options, and integration details, see the [TICK build and API summary](../../generated/tick/index.md).

## Explore the documentation

- [Tutorials](tutorial.md) — Compare duration factories and inspect arithmetic checks.
- [How-to guides](how-to.md) — Create durations and account for units and integer limits.
- [Explanation](explanation.md) — Understand durations, time points, calendars, and their roles.
- [Reference](reference.md) — Find core types, calendar engines, alarms, and synchronization functions.

## API

- [Native API reference](../../generated/api/tick/index.md) — generated from public source declarations and comments.
