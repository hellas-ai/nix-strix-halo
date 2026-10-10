# Eight observations inside the existing bounds

The separate v3 source raises both read-only sample caps from three to
eight. Global windows remain120 seconds; node windows remain at most ten
seconds and are capped by the actual node deadline and ticket. Two
consecutive zero-error observations, fixed identities/configuration and
all fatal error/foreign-client checks remain mandatory. Every failed sample
is retained. No sleep or mutation-command retry is added.

The same finite pair now guards the final stopped proof before reboot,
the prepared proof before all-four start, and post-health final snapshots.
The reboot pair fixes identities to the completed stop result. Prepared
and final pairs fix their initial fresh identity cohort while requiring
the original expected boots/configuration. Final check names and the
requirement for an actual new rank0 boot remain unchanged. Collector failure
still attempts independent owned closure and cannot qualify health.

Six focused local checks passed: eight-sample exhaustion/error refusals,
fifth-sample global and node acceptance, exact gate call wiring, and actual
`run()` final-collector failure/cleanup. Systemctl/network boundaries were
stubbed; unrelated inherited tests were not rerun. V1/v2 sources and runs
remain untouched. Existing failed-v3 and one-reboot authorization pins,
seven-key packet, original command sequences and retained-EX responsibility
remain unchanged. No live action was performed by the author.
