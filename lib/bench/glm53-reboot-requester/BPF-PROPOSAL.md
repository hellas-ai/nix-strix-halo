A second observer could cover gaps in the system-bus collector, but no BPF
collector is implemented or qualified by this change. It would have independent
ownership, files and readiness; it would not alter the frozen PM4 observers.

The proposed first hook is `signal:signal_generate`, filtered in kernel to target
PID 1 and a fixed source-reviewed signal list: SIGRTMIN+3/4/5/6/7,
SIGRTMIN+13/14/15/16/17 and SIGINT. The SIGRTMIN number must come from the pinned
node libc/systemd ABI. The tracepoint's target PID and result semantics must be
checked against that node's actual kernel source/format before selecting a
signal as successfully delivered. Record only numeric signal/result/target,
kernel time, current TGID/TID and a verified kernel birth field. The executing
task generating a signal is not necessarily the original human requester.

The second proposed hook is `syscalls:sys_enter_reboot`, emitting only kernel
time and current TGID/TID with the same verified birth basis. No raw arguments,
commands, stacks or task names are needed. An orderly reboot usually ends with
PID1's reboot syscall, so observing that alone identifies the finalizer, not
the initial requester. It cannot establish a watchdog/firmware cause.

Required source/CPU gates before constructing an executable collector:

1. Read and hash actual strix-1/4 kernel BTF and both tracepoint format files;
   attest exact boot/kernel identities. No target availability has been checked
   by this source-only task.
2. Pin the actual BTF layout of task_struct.group_leader/start_boottime, and
   verify its kernel definition. curtask.start_boottime is a thread birth; it
   must not be labeled a process birth when TID differs from TGID. Keep the
   kernel nanosecond birth as its own unit; conversion to /proc start ticks needs
   a separate source/CPU proof for that kernel's nsec_to_clock_t and USER_HZ.
3. Compile only after confirming BTF access and bpftrace/kernel compatibility.
   Make readiness a typed count of exactly the installed approved hooks, not
   merely an alive profiler PID or a silent stdout stream. Existing PM4 tests
   were source/parser tests, not evidence that a new observer starts promptly.
4. Under root-owned permission, qualify a separate harmless CPU stand-in signal
   and syscall control with layout, filter negative controls, early durable
   ownership, bounded startup diagnostics and exact descendant cleanup. No
   test signal should target PID1 and no reboot syscall should be invoked.
5. Only then freeze a distinct node helper with kernel-side filtering, node-side
   numeric JSON validation/hash redaction, exec-gated durable PID/birth receipts,
   bounded observation/startup/cleanup and no raw stdout/stderr persistence.

This is a proposal for root review. No BPF, tracepoint, signal, syscall,
installation, service or network action was performed while preparing it.
