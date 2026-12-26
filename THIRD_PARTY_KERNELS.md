# Third-party GPU kernel

`kernel_sm120_stage10_5090.cubin` is the Stage 10 drop-in sm120 kernel from
[`kacper-daftcode/kangaroo-sm120`](https://github.com/kacper-daftcode/kangaroo-sm120),
release [`v1.0.0`](https://github.com/kacper-daftcode/kangaroo-sm120/releases/tag/v1.0.0)
(2026-12-08). The upstream source and binary are distributed under GPL-3.0;
this project is also GPLv3 (see `LICENSE.TXT`).

- Binary filename: `kernel_sm120_stage10_5090.cubin`
- SHA-256: `5766d6dad1cf4a979e9636ee409d53e4eec18ecf799231c672f0aaa7ad8262d9`
- Upstream build target: sm120a, block size 256, group size 24, 1,000 steps,
  seven inversion blocks on the RTX 5090.
- Selection: desktop RTX 5090 with 170 SMs by default; `-generic` selects
  the CUDA fallback. Other sm120 GPUs, including laptop variants, default to
  the generic kernels.
- The original `kernel_sm120.cubin` remains in the repository under its own name.

The upstream release identifies this file as ABI-compatible with RCKangaroo
v4.0 for the configuration above. On the local RTX 5090 with CUDA 13.5, an
isolated test generated TAMEs, recovered known keys, and saved a Ctrl+C
checkpoint. A 35-second range-139, DP-24 solve displayed 22,676–22,710
MKeys/s with zero errors. This is a local measurement, not a guarantee of
throughput on another GPU or CUDA setup.
