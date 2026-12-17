# Strix Halo multikernel validation

A Strix Halo host completed the bare-metal multikernel lifecycle with Linux
`7.0.0-mk2`, booted over PXE. Its host boot ID stayed the same through every
runtime operation below.

The host created an 8 GiB pool from physical APIC IDs 24 through 31 and booted
two independent kernels from the packaged ELF `vmlinux` and static demo
initramfs:

| Instance | APIC IDs | RAM |
| --- | --- | --- |
| blue | 24-27 | 2 GiB |
| red | 28-31 | 2 GiB |

Both spawned kernels reported four online CPUs, Linux `7.0.0-mk2`, a private
PID 1, and about 2 GiB of memory. Blue was then deliberately crashed through
`/proc/sysrq-trigger`. Its console reported:

```text
Kernel panic - not syncing: sysrq triggered crash
Multikernel instance 1 shutting down
Instance 'blue' is no longer active (status: loaded).
```

The host stayed reachable with its original boot ID. Red stayed `active`
with its original boot ID and kept its heartbeat. Blue was respawned from
the loaded kernel image and came back with a new boot ID.

Finally both instances were stopped, unloaded and deleted. Kerf returned APIC
IDs 24 through 31 and the complete 8 GiB pool; the host again reported CPUs
`0-31` online without rebooting.
