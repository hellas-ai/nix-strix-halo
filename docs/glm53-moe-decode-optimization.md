The route-axis gate/up experiment needs actual eager C1/C4 operands at OMP
context depths before any component speedup can qualify for a model trial.
The observer retains BF16 inputs, quantized FP8 inputs/scales and unchanged
gate/up outputs at layers3/24/44, plus route/dispatch data at all42 MoE layers.
Four selected decode steps in each of four cohorts must complete on all ranks.
The exact request fixture preserves a14.5K or115K main with three approximately
8K review peers, ordinary temperature1/top-p.95 and independent request IDs.
Observation uses blocking transfers and provides no serving performance result.

Explicit Nix observer packages now build successfully (session90843, exit0).
The actual receipt is `lib/bench/results/glm53-moe-decode-observer-build-v1.json`,
SHA `1ab05cf6132bbc8a7e4a80d20b4048703f58194a2de62f7a529be4d111846f20`.
Seven installed producer groups passed in the Nix sandbox. The installed
saved-reader check also passed (session79644, exit0), including complete
four-rank CPU writer fixtures and25 corruption controls. Full source inventory
comparison finds exactly four hook insertions and one new observer among
3739 baseline Python files; all22 planned installed source pins match.
Native MSAR C++ is unchanged but its rebuilt ELF differs. Model numerical
equivalence remains unassessed. The failed first build's missing companion-file
error and terminal exit1 are preserved separately; the directory packaging fix
does not weaken a source or installed qualification check.

The runtime is `/nix/store/9dwlgp9bzb16p1xz0jp3bw3x59ya1v8z-sglang-rocm-gfx1151-moe-operands-0.5.20`
and launcher `/nix/store/vibfqh6226242gcipjqr2jqzqn81xc39-glm53-serve`.
The fresh staging controller uses the reviewed owned lifecycle and26 exact
remote file pins. Staging completed in session44317 with terminal exit0,
all26 pins on each of four hosts and16 zero-descendant owned command closures.
Root independently checked the owner/cleanup bijection, retained exclusive
lease, identical before/after production identities and seven typed integer-zero
idle counters. Those identities also match the completed v4 capture's restored
production. The actual stage result SHA is
`3d1820a4e1093158cabde4650cd228a7bf33af0569a9d2b95dccef51e7255076`;
the independent archive is `lib/bench/results/glm53-moe-observer-runtime-stage-v1.json`.
Staging has no serving mutation or GPU initialization. Live
collection still requires a source-bound root-owned arm, independent scheduler
PID/birth/boot identities, complete reader coverage and healthy restoration.
Checkpoint reconstruction must reproduce captured baseline C bit for bit
before timing the route-axis candidate. Balanced component trials and model
quality/OMP throughput checks remain prerequisites for promotion. Physical
DRAM traffic and the hardware roofline remain unqualified.

The reviewed request arm is now bound in separate `arm-bound-v1` and
`supervisor-bound-v1` files, preserving the unbound source proposals. Their
bodies match the reviewed originals exactly except the six build/stage/namespace
bindings and outer parent path/hash. Binding evidence is
`lib/bench/results/glm53-moe-operand-capture-bindings-v1.json`. Root checked
the actual build/stage hashes,26 local source/binary pins, fresh namespaces,
assembled candidate environment and6600-second outer without a live call.
Five focused CPU groups also passed, including the actual execute preparation
prefix: the previous copy order fails and the corrected order loads the copied
request fixture. The enlarged outer covers5534 seconds of command, idle and
cleanup allowances plus1066 seconds of setup headroom. Collection is a single
root-owned lane; successful HTTP requests alone do not qualify its captures.

The bound outer was launched as tool session56575. The latest poll confirms
it is live in candidate startup; no capture completeness, restoration or
performance result is available yet. Its fresh run label is
`codex-moe-operand-capture-v1`, with a separate outer supervisor namespace and
`codex-moe-operands-raw-v1` producer directory. The same handle must be polled;
an observation timeout does not authorize a duplicate launch.
