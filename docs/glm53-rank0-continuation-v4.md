# Per-host clean capture pairs within the existing bounds

V4 keeps the existing scanner and all-four-host rounds. Within the same
maximum eight rounds and 120-second window, each host must produce two
consecutive complete zero-error captures. Every observed row, including
FD-disappearance rows and rows after a host has qualified, must preserve
the fixed boot/configuration/main/cgroup/client anchors. Foreign clients,
other errors and identity changes abort the whole attempt.

A later eligible FD-disappearance error resets that host's current streak
but retains its latest previously certified pair. The selected maps contain
unchanged native rows, with sample filenames/hashes, indices, row hashes
and original capture times in the pair proof. They are asynchronous per-host
pairs; they do not assert atomic captures, synchronized host clocks, two
globally clean rounds or fleet exclusivity. All original failed observations
remain in the sample artifacts. The preflight receipt binds the pair proof.

The pinned T1248 eight-round dataset replays successfully at round seven:
hosts 1/2/3 select rounds 6/7, and host 4 selects 4/5. The replay is local
analysis of existing observations, not a new live preflight or health proof.
Six targeted CPU checks cover that exact native-row/provenance replay,
fatal changes after certification, one-host exhaustion, the unchanged
120-second deadline, preflight binding and byte-exact mutation boundaries.
The immediately-before-mutation per-node two-clean requirement and its
maximum eight samples/ten-second/ticket caps are unchanged. No command
retry, scanner-error suppression, threshold change or live action is added.

V1/V2/V3 sources, failed runs and the original one-reboot authorization
remain unchanged. V4 keeps the seven-key approval packet, source-bound
fresh preflight, actual new-rank0-boot requirement and root-owned retained
EX description. Neither this local qualification nor configuration hashes
attest current loaded GPU/model state or physical fleet exclusivity.
