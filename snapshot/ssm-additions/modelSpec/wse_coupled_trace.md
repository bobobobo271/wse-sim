# Coupled per-instance native trace selection

The core adapter initializes its own PipeView and SwimLane sink before building
TimingSim. `GFSIM_CORE_TRACE_PREFIX` selects unique `.core<ID>` paths. The optional
`GFSIM_CORE_TRACE_IDS` comma-separated logical core IDs restricts sinks, while
`GFSIM_CORE_TRACE_WINDOW=first:last` applies the existing native TraceLogger cycle
filter after session construction. The filter changes collection only, never
core clocks, issue, external requests, retirement or functional state. IDs and
cycles are per instance; Work/Xfer still share the host's physical timeline.

A run manifest must retain these environment values. Events outside the window
are uncollected, not idle. Interval boundaries remain the original native cycle
values; downstream converts cycles using the core clock and actual global start.
System launch/complete and memory/network events remain full-run traces.

Verification compares result bytes, retirement and canonical external events
between identical traced and untraced bundles. Native records retain core ID,
original_cycle and PC-to-IR mapping. Selected interval endpoints must be valid.
