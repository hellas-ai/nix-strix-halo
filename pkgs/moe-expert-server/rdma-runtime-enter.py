#!/usr/bin/env python3
"""Enter a private /nix/store view backed by a staged runtime.

This is used only on a node that does not already have the test runtime.  The
caller creates a new user and mount namespace before invoking this helper, so
the tmpfs mount and store-path symlinks are private to one test process.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path


MS_REC = 16_384
MS_PRIVATE = 1 << 18
STAGED_STORE = Path(
    os.environ.get("RDMA_TEST_STAGED_STORE", "/tmp/rdma-runtime-root/nix/store")
)


def mount(
    source: bytes | None,
    target: bytes,
    filesystem: bytes | None,
    flags: int,
    data: bytes | None,
) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    result = libc.mount(source, target, filesystem, flags, data)
    if result:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), os.fsdecode(target))


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: rdma-runtime-enter.py COMMAND [ARG ...]")
    if not STAGED_STORE.is_dir():
        raise SystemExit(f"staged store is missing: {STAGED_STORE}")

    # Make propagation explicitly private before hiding the node's system
    # store.  This namespace is discarded when the one test process exits.
    mount(None, b"/", None, MS_REC | MS_PRIVATE, None)
    mount(b"tmpfs", b"/nix/store", b"tmpfs", 0, b"size=4m,mode=0755")
    for source in sorted(STAGED_STORE.iterdir()):
        os.symlink(source, Path("/nix/store") / source.name)

    os.execvpe(sys.argv[1], sys.argv[1:], os.environ)


if __name__ == "__main__":
    main()
