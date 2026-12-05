# TriFold-CUDA Benchmarks

Standard benchmark grid: crop sizes $N \in \{128, 256, 384, 512, 768\}$, pair channels $C = 128$, heads $H = 4$, head dim $D = 32$ (to be confirmed in Milestone 1).

## Triangle Attention (Starting-Node) — Forward

### Hardware: TBD

| Crop Size ($N$) | PyTorch Eager (ms / GB) | `torch.compile` (ms / GB) | Naive CUDA (ms / GB) | Tiled CUDA (ms / GB) | Speedup vs. Eager |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 128 | — | — | — | — | — |
| 256 | — | — | — | — | — |
| 384 | — | — | — | — | — |
| 512 | — | — | — | — | — |
| 768 | — | — | — | — | — |

## Triangle Attention — Forward + Backward

| Crop Size ($N$) | PyTorch Eager (ms / GB) | `torch.compile` (ms / GB) | TriFold-CUDA (ms / GB) | Speedup vs. Eager |
| :---: | :---: | :---: | :---: | :---: |
| 128 | — | — | — | — |
| 256 | — | — | — | — |
| 384 | — | — | — | — |
| 512 | — | — | — | — |
| 768 | — | — | — | — |

## Triangle Multiplicative Update

| Crop Size ($N$) | PyTorch Eager (ms / GB) | `torch.compile` (ms / GB) | TriFold-CUDA (ms / GB) | Speedup vs. Eager |
| :---: | :---: | :---: | :---: | :---: |
| 128 | — | — | — | — |
| 256 | — | — | — | — |
| 384 | — | — | — | — |
| 512 | — | — | — | — |
| 768 | — | — | — | — |
