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
