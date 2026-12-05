# TriFold-CUDA

Custom C++20 and CUDA kernels accelerating the $O(N^3)$ **Pairformer / Evoformer** bottlenecks in AlphaFold3 / OpenFold3-style biomolecular structure prediction:

1. **Fused Triangle Attention (Forward + Backward):** Online-softmax tiled attention over the $N \times N \times C$ pair representation with shared pair bias and a memory-efficient analytical backward pass.
2. **Fused Triangle Multiplicative Update:** Fused normalization, gating, and batched outer-product contractions to eliminate intermediate HBM materialization.

Exposed as first-class PyTorch custom operators (`TORCH_LIBRARY`, `torch.library.register_fake`, `torch.library.register_autograd`).

## Repository Layout

```text
.
├── csrc/                       # C++20 / CUDA kernel sources & PyTorch bindings
├── trifold_cuda/               # Python package, reference ops, & custom op wrappers
├── tests/                      # pytest correctness, gradcheck, & opcheck suites
├── benchmarks/                 # Latency (ms) & peak VRAM (GB) benchmarks
├── DEVLOG.md                   # Engineering log (bottlenecks, optimizations, takeaways)
├── BENCHMARKS.md               # Recorded benchmark & Nsight profiling tables
└── trifold_cuda_project_plan.md
```

## Local Development Setup (M2 MacBook Air)

```bash
# Install Python dependencies (PyTorch, pytest, ruff, modal) via uv
uv sync

# Authenticate Modal for cloud GPU execution
uv run modal setup
```

## Project Roadmap

- [ ] **Phase 0:** GPU architecture, roofline analysis, FlashAttention, & Evoformer foundations + toolchain check
- [ ] **Milestone 1:** Reference PyTorch implementations, `pytest` suite, & baseline benchmarks
- [ ] **Milestone 2:** PyTorch custom op plumbing (`TORCH_LIBRARY` / `opcheck`) & naive CUDA forward kernel
- [ ] **Milestone 3:** Flash-style IO-aware tiled Triangle Attention (Forward) + `ncu` tuning
- [ ] **Milestone 4:** Analytical backward pass & multi-axis gradient reduction
- [ ] **Milestone 5:** Fused Triangle Multiplicative Update kernel
- [ ] **Milestone 6:** End-to-end Pairformer block, Modal H100/B200 benchmarks, & portfolio polish
