# HPC + AI Fusion: CUDA Case Study

This repository contains a 3-hour lab case study for COE-509 (MS/PhD level).

## Goals

- Implement a GPU stencil kernel for the 2D heat equation in CUDA C++.
- Implement the forward pass of a 2-layer MLP in CUDA C++ (inference only).
- Compare GPU PDE solver vs neural surrogate in runtime and accuracy.

## Structure

- `src/heat_solver.cu`: CUDA implementation of the 2D heat equation.
- `src/mlp_inference.cu`: CUDA implementation of the MLP forward pass.
- `src/main.cu`: Driver program (initialization, timing, MSE).
- `include/*.h`: Headers for the above.
- `data/*.bin`: Pretrained MLP weights exported from PyTorch.
- `utils/plot_heatmap.py`: Plot `N x N` or `16 x 16` fields as heatmaps.
- `utils/roofline_check.py`: Simple arithmetic-intensity / bandwidth checker.

## Build

Assuming CUDA and CMake are installed:

```bash
mkdir build && cd build
cmake ..
make

Note: This produces hpc_ai_fusion.

Generate Weights:
utils/train_mlp_export.py

Run:
./hpc_ai_fusion

The program prints:
- PDE runtime
- Surrogate runtime
- Speedup
- MSE between PDE and surrogate outputs

Optionally, it writes results to .npy or .txt for plotting in Python.