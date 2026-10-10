The three standalone scripts in `lib/bench/fp8-route-transpose-wrapper/root-{seal-fixture,qualify-freeze,audit-freeze}.py` prepare, qualify and audit the root-owned `fp8-route-transpose-graph-fixture-v1` bundle. They adapt the reviewed BLOCK_N scripts and read the integrated `/mnt/Home/src/nix-strix-halo-glm53-roofline` source. They do not launch a parent, run kernels or perform fleet operations. They are source drafts; neither preparation nor freezing has been executed by their author.

The exact inventory is 23 files: 12 from the unchanged helper's preparation, four inherited test files, six reviewed source files and the parent. The only parent sealing changes are its two `UNSEALED_ROUTE_TRANSPOSE_DRAFT_NO_LIVE_RUN` hash values. The source guard and reviewed numerical, graph and ownership code remain unchanged.

The qualifier runs 52 actual frozen CPU tests: 16 transpose, 18 parent/guardian, 11 graph and seven native tests. The four unsealed bridge tests remain a preserved review file and are excluded from that total. Flat `test-transpose.py` imports the frozen helper, whose three prepare-only asset paths originally point into the repository layout. The qualifier relocates only `FEASIBILITY`, `TRANSPOSED` and `CONTRACT` to their verified flat bundle copies before loading the actual test methods. It changes no helper or test bytes and records those paths and hashes. A module import barrier rejects real Torch/Triton imports; CPU mocks used by the retained tests remain explicitly outside native evidence.

Root must supply the draft review file and its SHA256 to sealing. The offline root review (`02d52a0c…`), independent source review (`11dbd5de…`), VK draft review (`ce57e3d7…`) and source-reuse reproduction (`42d13faf…`) are pinned separately. The seal summary supplies the new manifest hash. The qualifier takes that hash and writes a fresh CPU receipt; the independent audit takes the manifest hash, CPU receipt hash, qualifier script and draft review pin.

After root has reviewed the scripts, the intended commands are:

```sh
python3 -B root-seal-fp8-route-transpose-fixture-v1.py --draft-review ROOT_REVIEW_PATH --draft-review-sha256 ROOT_REVIEW_SHA
python3 -B root-qualify-fp8-route-transpose-freeze-v1.py --manifest-sha256 MANIFEST_SHA
python3 -B root-audit-fp8-route-transpose-freeze-v1.py --manifest-sha256 MANIFEST_SHA --cpu-receipt CPU_RECEIPT_PATH --cpu-receipt-sha256 CPU_RECEIPT_SHA --qualifier-script QUALIFIER_SCRIPT_PATH --draft-review ROOT_REVIEW_PATH --draft-review-sha256 ROOT_REVIEW_SHA
```

The independent audit verifies the full flat inventory, source correspondence, origin pins, two parent substitutions, actual parent/helper CPU verifiers, installed API source pins and bound test counts. All outputs must be fresh, have no symlink ancestors and remain outside sealed origins. Native95 equality and all 16 captured timing groups remain unmeasured. This preparation provides no model quality, end-to-end gain, workgroup execution-order, cache cause or physical roofline claim.
