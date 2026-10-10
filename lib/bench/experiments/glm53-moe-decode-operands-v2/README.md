Fresh source-only h6 collector and strict saved operand reader. Every v1 byte remains in the sibling v1 folder. Start with [producer-source-handoff.md](producer-source-handoff.md), [build-plan.json](build-plan.json) and the deliberately unbound [runtime-plan-unbound.json](runtime-plan-unbound.json).

[check-rebase.py](check-rebase.py) compares all 3,739 Python files; [test-source-plan.py](test-source-plan.py) checks the exact kernel/FN AST and hooks; [test-producer.py](test-producer.py) checks the actual source callbacks and full writer inventory. [test-reader.py](test-reader.py) exercises four complete actual CPU writer captures and corruption controls. None runs model arithmetic, GPU work, fleet calls or a lease.

The saved-only [read-operands.py](read-operands.py) requires the bound plan and all four externally supplied producer PID/birth/boot identities. PASS means complete structural source/geometry/storage correspondence. Loaded-weight identity, numerical or graph equivalence, sampling law, model performance and physical DRAM remain unassessed.

The repository now exposes explicit experimental Nix packages:

```sh
nix build --no-link --json .#sglang-glm53-moe-observer-rocm .#glm53-moe-observer-serve
```

The observer package runs the complete base runtime's installed checks before
applying this folder's patch with zero fuzz and offset. It then runs the
portable installed producer check against its own output. The observer launcher
uses that package through the existing rank-launcher function. These named
packages do not change the default production runtime or enable observation;
the plan environment switch remains required. An actual build receipt and
root-bound staging/capture arm are separate prerequisites for live collection.
