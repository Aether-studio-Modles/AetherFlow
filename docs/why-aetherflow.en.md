# Why write another training framework

> 中文版：[why-aetherflow.md](why-aetherflow.md)

AetherFlow is not "a better PyTorch". It is a **constraint-driven** implementation:
a handful of engineering constraints are fixed first, and then we look at what can
be built under them. That order explains choices that look unnecessary from the
outside — no tape-based autodiff, no operator library, no runtime dependencies —
all of them come from constraints, not taste.

## Constraints come before features

### 1. Runtime depends on numpy only

The people who own training machines are not the people who own inference
machines. Inference has to pass image approval, meet cold-start budgets, and run
data preprocessing and validation on hosts without a CUDA toolchain. So:

- graph definition, shape inference, `verify()`, the reference backend, and
  checkpoint I/O use numpy only;
- cupy / torch / ROCm are **optional**; when absent, the corresponding backend is
  explicitly unavailable;
- the `torch.export` adapter declares its version matrix at import time
  (`torch>=2.9,<2.14`) and refuses anything outside it instead of guessing.

The cost is that we cannot reach for `torch.nn.functional`: every backward has to
be written here. The payoff is that the same repository installs with one command
on CPU, V100, A800, and RX 7650.

### 2. No silent fallback

The most expensive debt a framework can take on is "unsupported here, so let's
take a slower path". It turns a compile-time rejection into a result that is
correct but 8× slower, and nobody notices.

AetherFlow writes rejection into the contract:

- every backend declares `capabilities`; a dtype, shape, or operator outside that
  table raises `UnsupportedFeature` before `execute`, and the message names the
  specific item and why it is not supported;
- the conformance suite counts `refused` separately — a refusal is a **pass**,
  not a failure;
- lossy runtime options are off by default: memory pool, graph replay, automatic
  Winograd selection, NCCL retries. Enabling one requires an explicit call, and
  leaves either a callback or a record.

The cost is a higher barrier to "just works": the first run of a real model may
produce a string of `UnsupportedFeature` errors. But those messages are
actionable, unlike "it runs, but slowly".

### 3. One IR, several backends

The same graph has to run in three places: numpy (reference), CUDA (cupy +
NVRTC), and HIP (`backends.hip` + hipRTC). Today there is exactly one working
frontend adapter (`torch.export`); hand-written graphs go through `Graph` /
`EagerGraph`. ONNX exists only in the roadmap — it is not implemented, so it is
not claimed.

This works because the IR is the only specification: shapes, dtypes, broadcasting,
and reduction order are pinned in the graph, and a backend only has to turn that
IR into device code. Therefore:

- the reference backend *is* the semantics; every optimized result must match it
  bitwise or within tolerance;
- a new backend needs to understand nothing from the Python layer — implement the
  execution contract and you are done;
- a frontend needs to understand no backend — emit valid IR and pass `verify`.

This is also why graph replay, fusion, and memory pooling can be expressed as
**transformations of the IR** rather than modifications to a backend.

### 4. Correctness before speed

Every claim gets correctness evidence before it gets a number:

- training comparisons check the full loss, every parameter gradient, and one
  optimizer step before measuring time;
- the device-resident decode path is compared token by token against the host path;
- HF export is compared tensor by tensor, bitwise, then checked with a logits
  tolerance;
- every optimization ships with an ablation that turns the fusion off and proves
  bitwise equality.

This is why the numbers were unflattering for a while: the first 0.5B training
step was **1.76× slower** than torch eager. We kept that number, labelled it "the
gap has not yet been decomposed per operator", and then decomposed it — first in
phases (forward / backward / optimizer), then per node with nsys. Almost all of
the gap was in GEMM, and the reason was not our code: the process loaded the
system CUDA 12.4 `libcublas`, which dispatches f32 GEMM to the generic
`magma_sgemmEx`; torch loaded the pip 12.6 build via its wheel RPATH and got the
`volta_sgemm` kernels. On the same V100 that is 8.8 vs 12.4 TFLOPS, and 189 vs
116 ms for the whole step. After making library loading prefer the pip directory,
the step dropped to 116.7 ms against 151.4 ms for torch eager on that machine
(DESIGN 5.374).

So the order here is: a number first, then a decomposition, and only then code —
and the cause is often "we loaded the wrong build of someone else's library",
not "our kernels are too slow". cuBLASLt algorithm selection, epilogue fusion in
backward, and vectorization of the elementwise kernels are still candidates; no
measurement, no patch.

The scale this produces: 127 IR operators, 3806 tests (466 skipped locally, ruff
clean); the reference backend covers all 196 conformance cases, CUDA covers 126
operators with 3 refusals declared by capability, HIP covers 121 with 10 refusals
(including FFT, which has no rocFFT binding).

## Where the gains are real

The gains come from **removing round trips** and **collapsing dispatch**, not
from "hand-written kernels beat cuBLAS":

| Scenario | Number | Why it works |
|---|---|---|
| Device-resident decode (A800, 24 layers) | 81.2 → 8.2 ms/token | Per-step state no longer round-trips to the host |
| Continuous batching, capacity=8 | 66.1 → 491.6 tok/s | Host-step cost is almost independent of row count; only device residency gives a marginal gain |
| `transformer_block` graph replay (HIP) | 5.90 → 0.83 ms | Dozens of kernel launches collapse into one |
| Startup (kernel cache hit) | 0.472 → 0.213 s | Compilation artifacts are persisted per toolchain version |

Conversely, GEMM peak throughput and wide-channel 3×3 convolutions are still not
where AetherFlow wins: the 1.4–3.7× gap on convolutions in BENCHMARKS comes from
exactly this — host cost is no longer the bottleneck, and what remains is the GEMM
itself. Full-step training at 0.5B is now 1.30× faster, but that gain comes from
graph replay collapsing torch eager's per-operator dispatch; both sides run the
same GEMM kernels. The distinction matters — do not read it as "our GEMM is
faster".

## What we do not do

- **General-purpose autodiff.** Backward is written per model. That makes the cost
  of a new model visible: either reuse an existing block or add a backward and a
  gradient check.
- **A distributed scheduler.** ZeRO-1/2/3, NCCL collective calls, retries that
  rebuild after failure, and resuming under a changed world size are provided; job
  orchestration is not. That belongs to K8s or Slurm.
- **A serving stack.** There is a scheduling core for continuous batching and beam
  search, but no HTTP server, routing, or multi-tenancy.
- **Anything unverified in the capability table.** fp8 is QDQ simulation only
  (5.371; the GEMM underneath is still f32), context parallelism is explicitly not
  done and the missing pieces are documented (5.373), and MoE stops at single-device
  routing plus a load-balance loss — no expert parallelism. ONNX is the same story:
  planned, not implemented.

## Who this is for

- Teams that need training or inference in **restricted environments** (no torch,
  image approval, mixed GPU/ROCm fleets);
- people who accept "get rejected once, then read why";
- people who want model structure, parallelism strategy, and export format in their
  own hands instead of waiting on an upstream PR.

Not for: anyone who just wants to call HuggingFace Trainer, or a team that needs
immediate coverage of several hundred operators.

## Where to start

- [QUICKSTART.md](../QUICKSTART.md): running in ten minutes;
- [DESIGN.md](../DESIGN.md): the only specification, with a "why" and experiment
  log behind each conclusion;
- [BENCHMARKS.md](../BENCHMARKS.md): numbers, measurement protocol, and reproduction
  commands;
- [CONTRIBUTING.md](../CONTRIBUTING.md): how to file issues and run the tests.
