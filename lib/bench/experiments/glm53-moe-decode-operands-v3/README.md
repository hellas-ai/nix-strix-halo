Fresh source-only v3 observer patch against the same h6 runtime. The only functional runtime change from sibling v2 is the declared `ForwardBatch.glm53_moe_decode_operands: Optional[dict] = None` field. Producer, strict reader, callbacks and arithmetic bytes are unchanged. Both original folders and failed capture evidence remain untouched.

The installed CPU gate executes the actual pinned eager `load_batch`/registry `extract_buffer` methods and actual ForwardBatch field declarations: old v2 drops the dynamic packet; v3 retains the same packet object in both copy lanes. All 16 selected surrogate forwards then pass through the actual registry lane into the complete writer. GPU copies, live observer enablement and native/model execution are unassessed.

Local checks:

```sh
python3 -B check-v3-delta.py
python3 -B test-source-plan.py
python3 -B test-producer.py
python3 -B test-reader.py --source /absolute/patched/sglang --installed
```

The fresh runtime plan has 24 source pins (including both unchanged copy-path modules); future staging needs 28 pins including the four binary/launcher files. Capture/fixture/peer bindings remain null. See [producer-source-handoff.md](producer-source-handoff.md), [build-plan.json](build-plan.json) and [cpu-v3-delta-check.json](cpu-v3-delta-check.json). The reader's saved-only API and independent identity requirements remain unchanged. No package build, fleet work, lease or capture was performed.
