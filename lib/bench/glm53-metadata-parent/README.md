This prospective parent runs six fixed read-only inspections: the production unit on strix-1/2/3/4, then current manager watchdog settings on strix-1/4. It does not contact model APIs, use GPUs, trace DBus, or change services. No campaign exclusive lease is required for these metadata reads. Only the root agent may review and execute it.

`prepare.py` copies these sources and a fixed plan into a fresh bundle. It verifies the separately frozen reviewed service and corrected watchdog helpers, and the three root-approved tool hashes, without running them. The prepared plan pins the Python closure and source inventories; source-to-deployed-binary derivation correspondence remains **UNASSESSED**.

Before queries, each node verifies the entire parent/helper inventories and resolves and checks systemctl, busctl, and setsid against the approved hashes. A mismatch refuses execution and records only the tool classification and expected/actual hashes. The bootstrap records its boot/PID/birth durably before executing the guardian. The guardian owns its own session and records ownership before releasing an exec-gated helper; the helpers likewise register every query before execution. File hashes and fixed paths are allowed; environment values, arguments, journal messages, and command lines are excluded.

Every case attempts independent remote cleanup, including after partial bootstrap, timeout, or successful completion. A durable stop marker blocks delayed startup. Cleanup verifies the source inventory before importing the guardian, matches boot and PID birth, uses pidfds for exact signals, and protects PID1 and service MainPIDs. Old-boot receipts are explicitly ignored. Local SSH children keep their leader reserved with WNOWAIT until descendant cleanup; the final aggregate deliberately makes no historical leader-reservation claim. Cleanup PASS covers recorded/current owned observer descendants; it does not certify model health or attribute service restarts.

The per-case helper deadline is90 seconds, run-SSH deadline120 seconds, and independent cleanup-SSH deadline65 seconds. Remote graceful cleanup is bounded by40 seconds, then1 second TERM and10 seconds KILL. Query deadlines and cleanup are finite in user space; filesystem/kernel stalls can exceed these limits. A failed or interrupted inspection still attempts cleanup and records failure. Reusing the frozen output label is refused.

Source qualification is `python3 test-parent.py`:23 pure CPU tests with all network, subprocess, and signal operations mocked. The tests execute the actual generated bootstrap source under mocks and cover source/tool pin rejection before exec, successful and failed cleanup, raw-output hashing, old-boot exclusion, PID1/model protection, strict typed schemas, and inherited ownership gate ordering. This is not a live fleet qualification. The source-only result receipt and frozen bundle receipt pin the tested files and plan.

Root invocation after reviewing the frozen manifest:

```
/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3 FROZEN/src/parent.py --bundle FROZEN --manifest-sha256 REVIEWED_SHA
```

The parent may read alongside recovery, but observations during service transitions are only snapshots. Watchdog values describe current manager settings, not a historical reboot value or independently verified hardware timeout. The service result can PASS when a unit is inactive because PASS describes successful typed observation and cleanup.
