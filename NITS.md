# Nits

Project-local review queue for issues that are real but outside the active
change. Entries should be concrete, evidence-backed, and removed when fixed.

## Open

- [ ] `nix flake check` warns that the custom `benchmarks` and
  `hydraBenchmarkJobs` outputs are unknown. Either expose these through
  conventional flake outputs or document and suppress the intentional custom
  output warnings so a clean check is actually quiet.
- [ ] `vllmPairBenchEnv` is a `symlinkJoin` of vLLM and Ray. It exposes both
  commands, but Ray 2.56 child agents lose vLLM's Python and native-library
  closure: dashboard/runtime agents fail to import `ray`, and workers later
  fail to load `libgomp.so.1` unless `PYTHONPATH` and `LD_LIBRARY_PATH` are
  propagated explicitly. Replace it with a Python environment whose wrappers
  export the complete runtime environment to Ray descendants.
- [ ] `strix-halo-vllm-pair-bench` assumes two hosts, the default `gfx1151`
  package, and `br0.lan`. The current lab has four one-V620 (`gfx1030`) nodes
  on `eno1`; generalize host inventory, tensor-parallel size, ROCm target, and
  network interface instead of growing another hard-coded runner.
- [ ] The TheRock/vLLM runtime repeatedly probes the absent
  `/sys/class/scsi_host` on the minimal Strix systems, and optional Triton
  kernel discovery reports a missing `triton_kernels.matmul_ogs`. Neither
  blocked the 13B TP=4 run, but both obscure actionable distributed logs and
  should be made quiet or packaged correctly.
