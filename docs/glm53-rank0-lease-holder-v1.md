`lib/bench/glm53-rank0-lease-holder.py` retains one actual exclusive `cluster.lock` open description across the reviewed controller's read-only preflight, an explicit user decision, and approved execution. Its default mode checks only local source, helper pins and fresh namespaces. It does not run the controller, acquire a lock, create authorization, or inspect the fleet.

Root supplies the final controller path and exact SHA. The reviewed CLI is `--preflight --out PATH --lock-fd FD` and, separately, `--execute-approved --out PATH --lock-fd FD --approval PATH --approval-sha256 SHA`. The wrapper uses the exact B3 manifest and Owned/ownership/transport source hashes. It executes the pinned transport lease function through its actual AST, imports the two pinned ownership helpers, and initializes a fresh empty child ledger. Source checks guard every child launch and the decision transition. The controller source is copied byte-for-byte into the holder namespace; neither the original controller nor any existing frozen bundle changes.

Explicit `--hold-lease` is root-only. It opens and acquires EX once, or duplicates an already attested inherited `--lock-fd` (the duplicate shares the caller's open description). This retained FD passes through the exec-gated Owned child to every controller stage. It is never unlocked or reopened; it closes only after child cleanup and an aggregate cleanup attempt. Closing an inherited duplicate does not unlock the caller's surviving descriptor. Actual independent SH/EX probes and a same-description EX operation attest the retained lease before preflight, before waiting, at the decision, before execution and after owned zero. Lock inode equality alone is not the continuity claim.

The label reserves three fresh, separate namespaces under `G/runs`: `codex-rank0-lease-LABEL`, `codex-rank0-preflight-LABEL`, and `codex-rank0-approved-LABEL`. All three must be absent before any live child; used labels cannot be retried. The wrapper fsyncs its root PID/birth/boot identity and lease gate before releasing the preflight child's exec gate. Only the Owned children's identities populate the signal/cleanup ledger. No serving or foreign process identity is seeded.

After preflight exits zero with `PASS_READONLY_PREFLIGHT`, `PASS_PREFLIGHT_AND_OWNED_CLOSURE`, matching controller source and local cleanup proof, the wrapper seals every original preflight file by hash. It writes `pending-decision.json` and a concise announcement. The pending state does not authorize anything. Default approval wait is **3,600 seconds**, measured with one monotonic deadline, while the same FD remains held. Preflight has a 700-second child bound; approved execution has 2,200 seconds around the controller's own 2,100-second plan. Timeout never executes approval and never extends the wait.

Root entrypoint after independent source review and copying the exact reviewed controller/wrapper to fresh source paths:

```sh
/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3 -B \
  /ABSOLUTE/REVIEWED/glm53-rank0-lease-holder.py \
  --controller /ABSOLUTE/REVIEWED/glm53-rank0-recovery.py \
  --controller-sha256 FINAL_REVIEWED_CONTROLLER_SHA \
  --label FRESH_LABEL --hold-lease
```

Optional `--lock-fd FD` requires a preexisting actual EX lease and preserves caller ownership when the wrapper's duplicate closes. A local-only rehearsal omits `--hold-lease`; it does not preflight the fleet.

After an actual explicit user reply, root writes the authorization receipt (actual question/reply/id and one-host scope) and the controller's exact seven-key `GLM53_RANK0_REBOOT_APPROVAL_V1` packet. The wrapper neither manufactures nor infers either artifact. Root then writes a fresh `decision.json` atomically in the holder namespace. Its exact fields are:

```text
schema = GLM53_RANK0_LEASE_DECISION_V1
decision = APPROVE | DECLINE | CANCEL
lease_id, wrapper_source_sha256, controller_source_sha256,
preflight_sha256, preflight_result_sha256 = exact pending receipt values
```

APPROVE additionally requires `approval_path`, `approval_sha256`, `authorization_receipt_path`, and `authorization_receipt_sha256`. The packet must approve exactly `['strix-3']`, match the controller and original preflight path/hash, and bind the same actual authorization receipt SHA. DECLINE/CANCEL accept no approval fields and execute no approved child. Unknown fields, missing proof, stale lease/source hashes, original preflight edits or changed sources fail closed. Stable reads reject links, shared-write files and changing bytes. File UID attests filesystem ownership only; it does not identify the user or agent or prove that a reply occurred. Root remains responsible for writing approval only after the reply. The verified original packet bytes are copied unchanged to `root-approval-pinned.json` for the approved child.

Every child has an exec-gated identity receipt and exact owner/cleanup counterpart; cleanup requires positive identities, PASS/zero/reserved-leader certificates and aggregate zero. Unknown stdout and stderr are hashes, not raw text. Decline, cancel, deadline, controller failure and exceptions all attempt local closure before closing the holder descriptor. A controller timeout or failed result returns failure. These wrapper certificates prove **local owned closure only**. The controller's own result and remote receipts provide remote closure and health evidence. Cancellation during approved work does not certify remote completion. Neither local zero nor wrapper completion is a numerical/performance PASS or an exclusive-fleet claim.

The six focused CPU groups use the real B3 ownership helper and real inherited flock probes with a fake local controller containing no fleet/API/GPU/service/reboot calls. They cover default no-child/no-lock behavior; approved same-FD child transfer and preserved preflight; decline/cancel/timeout; inherited EX preservation and SH/unheld refusal; source/lease/preflight/authorization/host mutations; and namespace/cleanup-ledger refusal. No actual controller mode was run during preparation.
