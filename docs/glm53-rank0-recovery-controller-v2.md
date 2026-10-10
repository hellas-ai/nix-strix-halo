# FD scan correction for the recovery controller

The v1 read-only preflight refused GPU-client proof because it reported
disappearing FD entries. It made no mutations. The preserved v1 source and
failed run remain evidence of that refusal.

The scanner previously exhausted `Path.iterdir()` before reading the
returned FD links. On a self-scan, the iterator's directory FD had already
closed. An actual local process-only control reproduces the missing entry.
`os.listdir(open_directory_fd)` also duplicates and closes an internal FD,
so keeping only its original directory handle open does not fix that case.

V2 changes only `clients()`: it opens the FD directory, streams `scandir`
entries and reads each link relative to the retained directory FD while
the iterator is alive, then closes both handles. It retains the 8,192-FD
bound and every disappearance/read error. An actual local test closes an
independently owned ordinary FD during its read: the scanner still reports
`FD_DISAPPEARED`, and the strict stopped-client guard rejects it.

Seven local checks pass, including a comparison with the byte-pinned v1
scanner using real current-process proc metadata and FD reads. Only the
top-level proc iterator is restricted for that control. The source AST
comparison permits changes solely inside `clients()`; CLI, ownership,
approval, reboot, cleanup, configuration and health guards retain their
v1 bytes. V2 has not been invoked remotely by its author. A new actual
read-only preflight remains necessary before any authorization or mutation.

Root subsequently ran the v2 read-only preflight in
`G/runs/codex-rank0-preflight-recovery-v2-20261010T0359Z`. It completed
`PASS_PREFLIGHT_AND_OWNED_CLOSURE`, result SHA
`5863646b46b8a3d0c28ec2c89e4616829efde716071e55860ac2340705a34215`.
Both four-host cohorts retained their original boots, main PID/birth,
command, declared environment, base fragment, source and benign50 hashes.
The nine visible GPU clients belonged to production cgroups and each scan
reported zero errors. Eight exported remote zero aggregates and the local
child receipts passed. The independent saved audit is
`glm53-rank0-readonly-preflight-v2-vk-independent-v1.json`, SHA
`284a701362cc11f27a5afbffa1cb0af8f3269550450b9544471a4fbd79b8f7aa`.

The root lease holder keeps one actual EX description open while awaiting
the explicit one-strix-3 reboot decision. No approval packet or service
mutation has been created. Its pending state is not final owned closure or
production health. Root's request and concrete bounds are archived in
`glm53-rank0-recovery-root-review-pending-v2.json`; that receipt records
approval as pending. The earlier failed v1 preflight and its cleanup remain
separately archived, with no result promoted from its first snapshots.
