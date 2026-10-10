Historical MoE callback diagnosis, CPU only
=========================================

`check.py --sealed` reproduces the first direct-callback check against the exact
completed v1 plan and sealed native requests. ENABLED=True, TP4/EP1/PP1 topology,
four complete DECODE cohorts, absolute seq_len=P+1+step, request slots and token
positions are explicitly simulated. A validated plan is injected with a fresh
temporary output root. Actual installed prepare/attachment/context/invoke bodies
run with CPU packet tensors and quantizer/kernel surrogates. This produces a
complete temporary Writer, but does not exercise the intervening eager batch
copy or attest live enablement/grouping. Its original result is preserved as
`sealed-callbacks-cpu-original.json`.

`check.py --eager` reproduces the source defect. The actual ForwardBatch declares
101 dataclass fields, including the existing layer-input observer packet, but
the new MoE observer packet is only a dynamic attribute. The actual full
EagerRunner.load_batch and registry.extract_buffer methods both use
dataclasses.replace, which carries declared fields and drops this dynamic
attribute. Both the default registry path and SGLANG_EAGER_INPUT_NO_COPY path
lose it. A prospective one-field local AST control preserves the same packet
object in both paths. Existing runtime/source bytes are never changed. The
original result is preserved as `eager-copy-cpu-original.json`.

These checks compile the actual field declarations into a field-only standard
dataclass, omitting the mixin and other methods; metadata inputs and registry
slots are CPU surrogates. They import no real Torch/Triton and execute no GPU or
network operations. Both commands reproduce their archived result bytes exactly.

The current installed runtime uses ScheduleBatch directly; there is no
ModelWorkerBatch/get_model_worker_batch shim in schedule_batch.py. In the plain
generation path Scheduler.run_batch calls model_worker.forward_batch_generation
with that batch (scheduler.py:4397 under overlap; :4497 without overlap).
TpModelWorker.forward_batch_generation calls ForwardBatch.init_new (:610),
which attaches the MoE packet (:1008). ModelRunner's eager dispatch (:1870)
passes the batch to EagerRunner; its decode execution calls load_batch (:258)
before model.forward. Registry extraction returns dataclasses.replace (:506).
Thus ordinary eager decode can reach all intended classes while losing the
packet between initialization and the GLM MLP context (:875).

Glm5NextModel.forward loops over its normal layers (:1093); selected layers have
the MLP observer context in their ordinary forward method. The TBO branch is
separate and the producer explicitly rejects can_run_tbo. Mixed batches are
converted to EXTEND by EagerRunner and are excluded by the DECODE-only producer;
this limits C4 coverage unless actual complete DECODE cohorts occur. Neither
that grouping issue nor early main EOS explains why the packet is dropped in
both direct C1 eager copy paths. No alternate GLM forward method is needed for
this source defect.

The completed HTTP responses match sealed RIDs and origin lengths. Both C1
mains and both C4 mains generated 13 tokens; each C4 peer generated 64. HTTP
success alone does not attest the executed class/module, enable flag, actual
batch placement, source function calls or complete four-step observer coverage.
The packet-copy bug is a sufficient source defect; attribution as the sole live
failure cause remains unassigned. A later diagnostic needs independent enabled,
module and first-forward evidence as well as the declared-field correction.
