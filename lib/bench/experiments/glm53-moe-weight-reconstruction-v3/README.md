Fresh v3 corrects the scope contract for the exact `0wm…` observer package.
Historical v2 stays unchanged. Every reconstruction function, checkpoint range,
TP slice, gate/up order, scale stride and storage rule is identical to v2.

`expert_location_mapping=TRIVIAL_IDENTITY_SOURCE_CONTRACT` is the conditional
transform hypothesis. Actual GLM initializes non-None identity metadata even
with EPLB disabled. The CPU test now executes the actual non-None outer loader
and physical-to-local loader, with identity mapping surrogates on all four TP
ranks. It does not read live metadata tensors. `SCOPE_PROVENANCE` distinguishes
capture records, selected server settings, scheduler environment and source/config
derivations; it is not a dictionary of direct object readbacks.

`online_reload` and `loaded_object_state` remain `UNATTESTED`. Reconstruction
returns checkpoint-derived bytes only. The captured component must compare all
192 baseline outputs bitwise before any candidate execution. This cannot prove
historical no-reload, whole loaded-weight identity or model equivalence.

Run source/CPU qualification with `python -B test-reconstruction.py --out
/absolute/fresh-receipt.json`. The fixture never imports real Torch and records
no numerical GPU result. The prior observer source/build rebase provenance is
retained in the plan, without a new package build or deployment.
