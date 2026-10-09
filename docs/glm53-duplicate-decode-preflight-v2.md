# Prospective outer preflight receipt

`lib/bench/glm53-duplicate-decode-parent-v2.py` is a separate source revision.
The frozen outer v1, its consumed default checks namespace, and its idle endpoint
failure remain unchanged. Root reviewed and froze v2 separately as
`codex/duplicate-decode-parent-extra-checks-v2.py`, SHA256
`07cd2da9e38b05849519ce7ba7412c6206196dbb8b620f16ca45c2dc249237fd`.
The fresh `codex-duplicate-decode-control-v2-repeat1` run started on October 9
at 22:59:49 UTC after production recovery v6 passed. Its initial strict idle and
all-four production snapshots passed. It subsequently completed with restored,
outer-qualified `PASS_DECODE_SELF_CONTROL`; see the
[control result and scope](glm53-duplicate-decode-control-v2.md).

If the initial strict idle check or all-four initial snapshots fail, v2 writes
`result.json` in the fresh checks namespace with `FAIL_PREFLIGHT`, the phase and
exception type. It records that the inner driver and model launch were never
attempted. It does not persist the exception text or traceback, assess restoration,
or claim production health. The output namespace remains consumed and a retry
must use another fresh safe label.

After successful preflight, the existing inner invocation and independent final
health gates are unchanged. The outer retains its real EX lease through the
typed receipt, refuses SH/unheld descriptors without upgrading them, and keeps
the exact owner/cleanup filename bijection and sealed inner receipt checks.

Reproduce locally with `python3 -B
lib/bench/test-glm53-duplicate-decode-parent-v2.py`. This runs the existing 22
health scenarios against the new source and adds idle connection refusal and
partial initial snapshot failure. It checks all four snapshot attempts, no
driver launch, inherited EX retention, typed-only output and namespace refusal.
No HTTP, SSH, GPU or service operation is performed by the tests.
