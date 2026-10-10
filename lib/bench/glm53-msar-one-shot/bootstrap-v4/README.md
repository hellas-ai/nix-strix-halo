This fresh v4 changes the v3 interposer predicate only: a retry close is recorded
when `retry_fd >= 0` and the real fd matches it. It preserves the libc call,
return value and errno. Thus `close(-1)` retains EBADF and consumes no diagnostic
sequence number. The parser, guardian, two-instance payload schedule, patched
b61p library, ownership, EX lease, listener and production health gates remain
unchanged. All labels, compile receipts and eventual frozen files are fresh.

The CPU fixture tests invalid close both before and after actual retry
close/recreation. A separate control compiled from immutable v3 observer source
produces byte/hash matches for all four historical unknown records at sequences
51/43/111/94. This is a source-generated match; the original unknown bytes were
not retrieved or inserted into historical evidence. Upstream
`UnixSocketServer::stop()` calls close on its saved descriptor and sets it to -1,
so repeated destruction is a source-supported caller explanation. No saved
caller stack was measured. V3 remains FAILED_CPU_BOOTSTRAP_SUPERVISED.

Default source preparation is local-only:

```
python3 -B lib/bench/glm53-msar-one-shot/bootstrap-v4/freeze-local.py
```

After review root may add `--freeze`, then run pinned d64 Python in a dedicated
`setsid --fork --wait` invocation of the fresh frozen
`bootstrap-supervisor-v4.py --run --manifest-sha256 <exact hash>`. The library is
already staged by root; this preparation does not copy it or contact peers.
Host-only compilation never executes TcpBootstrap. Eventual CPU_TCP success
would qualify these bootstrap/payload paths only, without GPU/RDMA numerical,
model-quality or performance claims.
