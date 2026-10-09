# Global counter collection stops at the pinned driver source

Do not queue the proposed device-wide collector on the configured Linux 7.2.6
driver. The source contains a possible same-thread DQM mutex reacquisition
under a permitted successful profiler PMC lock request with an existing
ordinary compute queue. This was found offline; no live global ioctl or
observed kernel hang is claimed. The compact
[receipt](../lib/bench/results/glm53-global-counting-block.json) pins source,
patch and evidence hashes. Full function bodies remain in campaign artifacts.

The call path is `kfd_profiler_pmc` → `set_perfcount`, which holds
`dqm_lock(dqm)` while calling `pqm_update_mqd` for existing queues. That calls
the same device's `ops.update_queue`; both HWS and NO_HWS bind it to
`update_queue`, which takes `dqm_lock(dqm)` again. The lock is a nonrecursive
`mutex_lock(&dqm->lock_hidden)`. None of the five configured kernel patches
modifies amdkfd. Source identity comes from the saved kernel derivation and
cluster evaluation, not a fresh live driver probe. Permission failure would
avoid this path but also fail the required queue-coverage condition.

No collector or kernel patch was implemented. Even after an independent
driver review, successful SDK status alone cannot qualify all-queue counts:
the driver ignores individual queue-update errors and the SDK ignores global
lock errors. Existing/new queues in another process and retained PM4 coverage
still need controls. A single start-to-terminal-read window could avoid
per-dispatch SYSTEM fences inside the window, but start/read/stop endpoints
remain intrusive. The disabled frozen plan retains empty, cold 512MiB,
hot 512KiB/1MiB and retained-PM4 controls. GCEA counts would represent interface
request bytes after mode-specific calibration; the physical LPDDR boundary
remains unproven.
