# Project Plan: `TriFold-CUDA` — Custom CUDA Kernels for Biomolecular Structure Prediction

## 1. Project Overview & Goal
Build a standalone C++20 and CUDA library of fused, IO-aware GPU kernels that accelerate the $O(N^3)$ **Pairformer / Evoformer** bottlenecks in AlphaFold3 / OpenFold3-style protein-folding models:
1. **Fused Triangle Attention (Forward + Backward):** Online-softmax tiled attention over the $N \times N \times C$ pair representation with a shared pair bias and a memory-efficient analytical backward pass.
2. **Fused Triangle Multiplicative Update:** Fused gating, normalization, and batched outer-product contractions to eliminate intermediate HBM materialization.

The kernels will be exposed as first-class PyTorch custom operators (`TORCH_LIBRARY`, `torch.library.register_fake`, `torch.library.register_autograd`) so they work seamlessly with PyTorch autograd and `torch.compile`, and benchmarked against PyTorch eager, `torch.compile`, and field-standard kernels (e.g., OpenFold3 Triton / NVIDIA `cuEquivariance`) across realistic crop sizes ($N \in \{128, 256, 384, 512, 768\}$).

---

## 2. Agentic Collaboration Workflow (Instructions for Coding Agents)
To ensure deep ownership, genuine understanding, and steady momentum, **all milestones must strictly follow this 4-step loop**. Do **not** run long pre-lectures or quiz/exam-style "teach back" sessions.

1. **The 5-Minute Mental Model (No Lectures, No Pre-Quizzes)**
   * **Agent:** Provide a concise visual breakdown of the milestone—an ASCII diagram of tensor shapes/memory layouts, the exact math, and **2–3 concrete engineering trade-offs** (e.g., tile sizes, FP32 accumulation vs. BF16 storage, atomic vs. deterministic reduction).
   * **Developer:** Choose the design direction, ask clarifying questions, and proceed immediately.
2. **Agent Scaffolds the Boilerplate**
   * **Agent:** Implement 100% of the surrounding infrastructure—PyTorch reference implementations, `pytest` numerical correctness tests (`torch.allclose`, `torch.autograd.gradcheck`, `torch.library.opcheck`), build files (`setup.py`/CMake), and benchmarking scripts.
   * **Developer:** Run the baseline tests and benchmarks to establish concrete latency and VRAM numbers to beat.
3. **Build & Optimize the Core Kernel (Developer Picks Mode A or Mode B)**
   * **Mode A — "Fill the Hot Path":** Agent writes the kernel skeleton and leaves `TODO` blocks for the **15–30 core CUDA lines** (thread/block indexing, shared-memory loads, `__syncthreads()`, warp reductions, or inner loops). Developer writes those lines, compiles, and debugs against the test suite with the agent acting as a pair programmer.
   * **Mode B — "Profiler-Driven Optimization":** Agent writes a working naive kernel. Developer runs Nsight Compute (`ncu`) or Nsight Systems (`nsys`), shares the bottleneck metrics (memory throughput, warp stalls, bank conflicts, occupancy), and both diagnose and optimize iteratively.
4. **The Engineering Log (Replaces "Teach Back" Quizzes)**
   * **Developer:** After tests pass and benchmarks improve, write a **3–5 bullet entry** in `DEVLOG.md` / `BENCHMARKS.md`: *What was the bottleneck? What optimization was applied? What was the measured speedup/VRAM reduction?*
   * **Agent:** Review the log entry like a senior systems engineer doing a PR review—flagging any subtle misconceptions or hand-waving—before committing and moving on.

---

## 3. Key Dates & Hardware Availability
*(No hard deadlines—progress is self-paced based on these hardware windows.)*

* **Primary Development Machine:** Most day-to-day authoring, editing, git workflow, and CPU/MPS prototyping will take place on an **M2 MacBook Air** (no local CUDA GPU). CUDA compilation, GPU execution, and Nsight profiling will run remotely on either **Modal cloud GPUs** or the local **RTX 3060** machine when in Austin (e.g., via SSH / remote dev).

| Date Window | Location | GPU Access | Recommended Work Type |
| :--- | :--- | :--- | :--- |
| **Dec 4 – Dec 10, 2026** | Austin, TX | Local **RTX 3060** (`sm_86`) | Final exams (no coding pressure). Optional 10-minute `nvcc` + `ncu` environment check before packing up. |
| **Dec 11/12 – Dec 16, 2026** | Home | **Cloud GPUs only** (Modal) | Phase 0 learning sprint, repo scaffolding, PyTorch reference baselines. |
| **Dec 16, 2026 – Jan 4, 2027** | India | **Unavailable** (travel) | No active development. Optional offline reading on flights. |
| **Jan 4 – Jan 10, 2027** | Home | **Cloud GPUs only** (Modal) | Correctness-focused milestones (PyTorch C++ op plumbing, naive CUDA kernels, `pytest` validation). |
| **Jan 11, 2027 onward** | Austin, TX | Local **RTX 3060** + Modal | Heavy `ncu`/`nsys` profiling, SRAM/warp-level optimizations, backward pass tuning, and final H100/B200 benchmarks on Modal. |

---

## 4. Phase 0: Pre-Project Foundation
Complete these concepts before starting Milestone 1 so every design decision in the plan is intuitive:
* **GPU Architecture & Execution:** Grid/block/warp/thread hierarchy, SMs, SIMT execution, warp divergence, occupancy, and the memory hierarchy (HBM $\rightarrow$ L2 $\rightarrow$ Shared Memory/SRAM $\rightarrow$ Registers). *(Resources: "Give Me 30 min, I'll Make CUDA Click Forever" on YouTube; Modal's GPU Glossary.)*
* **Memory Bandwidth, Tiling & Roofline Analysis:** Global memory coalescing, shared-memory bank conflicts, arithmetic intensity, and diagnosing memory-bound vs. compute-bound kernels. *(Resource: Simon Boehm's "How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance".)*
* **Modern AI Kernel Patterns:** Operator fusion, eliminating intermediate HBM reads/writes, and IO-aware tiling + online softmax (FlashAttention). *(Resources: FlashAttention explainer; Horace He's "Making Deep Learning Go Brrrr From First Principles".)*
* **Protein-Folding Math (Evoformer / Pairformer):** How the $N \times N \times C$ pair representation encodes pairwise residue geometry, and why Triangle Attention and Triangle Multiplicative Update enforce geometric consistency at $O(N^3)$ cost. *(Resource: Kilian Mandon's "AlphaFold Decoded: Evoformer" on YouTube.)*
* **Toolchain Sanity Check:** Confirm `nvcc`, PyTorch with CUDA, and `ncu` run cleanly.

---

## 5. Engineering Milestones

### Milestone 1: Repo Scaffolding, Reference Implementations & Baseline Benchmarks
* **Goal:** Establish a rock-solid ground truth and reproducible benchmark suite before writing a single line of CUDA.
* **Deliverables:**
  * Clean repository structure (`csrc/`, `trifold_cuda/`, `tests/`, `benchmarks/`, `DEVLOG.md`).
  * Pure PyTorch reference implementations for **Starting-Node & Ending-Node Triangle Attention** and **Triangle Multiplicative Update**.
  * Parameterized `pytest` suite covering edge cases (non-power-of-2 crop sizes, padding masks, FP32 and BF16 dtypes, gradient checks).
  * Baseline latency (ms) and peak VRAM (GB) benchmarks for PyTorch Eager and `torch.compile` across $N \in \{128, 256, 384, 512, 768\}$.

### Milestone 2: PyTorch Custom Op Plumbing & Naive CUDA Forward Kernel
* **Goal:** Wire up modern PyTorch C++/CUDA integration and prove end-to-end numerical correctness on GPU.
* **Deliverables:**
  * Build system (`setup.py` with `CUDAExtension`) registering custom operators via `TORCH_LIBRARY` and `torch.library.register_fake`, validated with `torch.library.opcheck`.
  * Working naive global-memory CUDA kernel for **Starting-Node Triangle Attention (Forward)** handling the shared $N \times N$ pair bias and additive mask.
  * All `pytest` correctness tests passing against PyTorch reference within FP32/BF16 tolerances.

### Milestone 3: Flash-Style IO-Aware Tiled Triangle Attention (Forward)
* **Goal:** Eliminate the $O(N^3)$ HBM memory bottleneck and achieve a major speedup and VRAM reduction over PyTorch.
* **Deliverables:**
  * Tiled SRAM kernel using **online softmax** so the $N \times N$ attention matrix per slice is never materialized in HBM.
  * Mixed-precision execution (BF16/FP16 inputs with FP32 accumulation for numerical stability) and Ending-Node support (via strided indexing or axis permutation).
  * Iterative `ncu` profiling on RTX 3060: optimize global memory coalescing, resolve shared-memory bank conflicts, tune block/tile dimensions, and document roofline gains in `DEVLOG.md`.

### Milestone 4: Analytical Backward Pass & Multi-Axis Gradient Reduction
* **Goal:** Support full training by writing a memory-efficient, numerically accurate CUDA backward pass.
* **Deliverables:**
  * Custom CUDA backward kernel computing $dQ$, $dK$, $dV$, and $d\text{bias}$ by recomputing attention probabilities $P$ in SRAM once per tile rather than saving $P$ from the forward pass.
  * Solve the core Triangle Attention backward challenge—three distinct reduction axes ($dQ$ over keys, $dK/dV$ over queries, and $d\text{bias}$ summed across all $N$ outer slices)—explicitly benchmarking **atomic accumulation vs. deterministic partial-buffer reduction**.
  * Register with `torch.library.register_autograd` and verify with `torch.autograd.gradcheck`, `opcheck`, and BF16 gradient error measurements against FP32 ground truth.

### Milestone 5: Fused Triangle Multiplicative Update Kernel
* **Goal:** Accelerate the second major Pairformer bottleneck and demonstrate operator fusion mastery.
* **Deliverables:**
  * Fused CUDA kernel combining LayerNorm, gating projections, and the batched outer-product contraction (`outgoing` and `incoming` variants) to cut kernel launch overhead and intermediate memory allocations.
  * Forward + backward support passing full `pytest` and `opcheck` validation.

### Milestone 6: End-to-End Pairformer Integration, Cloud Benchmarks & Portfolio Polish
* **Goal:** Package the project so any ML systems engineer or recruiter immediately sees the depth of engineering.
* **Deliverables:**
  * Drop-in PyTorch `nn.Module` Pairformer block demonstrating end-to-end forward/backward speedup and peak VRAM savings (showing larger maximum crop sizes fit on a single GPU).
  * Final benchmark run on **Modal (H100 / B200)** comparing PyTorch Eager, `torch.compile`, `TriFold-CUDA`, and (where installable) OpenFold3 Triton / `cuEquivariance`.
  * Publication-grade `README.md` featuring: architecture diagrams, roofline & `ncu` before/after profiling tables, latency/VRAM scaling plots across $N$, and a crisp `DEVLOG.md` engineering narrative.