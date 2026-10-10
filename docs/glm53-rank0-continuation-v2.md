# Bounded read-only FD-race observations

`glm53-rank0-continuation-v2.py` is separate from the immutable v1 source.
It retains the original failed-v3 configuration/boot/cleanup/no-reboot
evidence and the exact existing one-strix-3 authorization and seven-key
approval packet. No service command or reboot gains an automatic retry.

Fresh preflight and execution entry collect at most three four-host
cohorts inside a120-second observation window. Two consecutive complete
zero-error cohorts are mandatory before entry is accepted. Every complete
or partial sample and fatal error is saved. The only observational error
eligible for another read is a positive `FD_DISAPPEARED` count. Original
boots/configuration, production client scope, cohort shape and fixed main,
cgroup and client identities must independently pass. An unanchored
preflight establishes its identity anchor from the first valid observation;
later observations must match it. Execution additionally matches the fresh
preflight anchor. Other errors, foreign clients and any identity, boot or
configuration change terminate the attempt. Read-only stage timeouts fit
the remaining window, reserving25 seconds for bounded owned-stage cleanup;
expired observations cannot be accepted. Failure cleanup remains mandatory.

Each mutation worker also takes at most three private read-only snapshots,
requiring two consecutive zero-error rows before its original command
sequence. Its window is the earliest of ten seconds, the actual monotonic
node deadline durably recorded before gated worker launch, and remaining
ticket lifetime. The first fresh stop main may differ from global entry,
as in v1; main, cgroup, client identities and configuration must remain
fixed between its node observations. Reboot, start and PATH repair require
clean inactive rows with no main, cgroup or clients. Snapshot actions remain
single observations handled by the global collector. Every node sample and
decision remains in its private `remote_out`. Ticket checks still precede
each command; neither observational acceptance nor sample exhaustion retries
a command. Normal owned cleanup can continue after an observation expires.

Thirteen local checks passed: six inherited guards targeted at the new
source, four global collector controls and three actual-worker/per-node
controls. The inherited worker tests stub the new observer to retain their
original final-guard scope; the three new worker controls execute the actual
observer with snapshot/ticket boundaries mocked and all systemctl calls
stubbed and asserted. They cover bad-first/two-clean success, exhausted and
nonretryable errors, identity/configuration/foreign-client refusal, and
the exact one-time reboot/start/repair command sequences. No live network,
GPU, service or approval action was performed. Root owns fresh preflight,
the retained EX lease, approval packet and any execution.
