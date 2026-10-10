The completed v3 arm remains `FAILED_CPU_BOOTSTRAP_SUPERVISED`. All four native
executables exited 0 and saved the 35 required bootstrap/payload phase records.
Its strict observer gate failed because each rank lost one invalid numeric row,
leaving sequence holes 51/43/111/94. The v3 source-generated `close(-1)` record
matches all four retained unknown hashes and byte lengths. The v4 observer adds
`retry_fd >= 0`; its CPU fixture preserves EBADF/errno without consuming a
sequence number. Historical files and the failed result are unchanged.

Valid saved records show SO_ERROR=ECONNREFUSED (111) 17 times on strix-2 and 13
times on strix-1, actual retry closes and socket recreations, and eventual
SO_ERROR=0 followed by all payload phases. Strix-3/4 show no 111 records. This
observes the new CPU control's socket errors; it does not assign the initiating
cause of the earlier failed native arm. No GPU/RDMA numerical or performance
conclusion follows from these CPU TCP payload records.

The prior library staging result is PASS on all four hosts. V3's five production
and cleanup checks also passed: unchanged production identities/dropins, exact
42/stop, seven idle zeros and local/remote owned zero with retained EX closed.
The outer receipt still reports failure and unproven complete payload closure;
this saved audit does not relabel it. Reproduce locally with
`lib/bench/glm53-msar-one-shot/audit-bootstrap-stage-v3.py`; its compact receipt is
`lib/bench/results/glm53-msar-stage-and-tcp-v3-saved-audit-v1.json`. It only reads
terminal local archives and hashes their inputs.
