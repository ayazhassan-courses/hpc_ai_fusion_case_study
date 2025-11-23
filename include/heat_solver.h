#pragma once
#include <cuda_runtime.h>

void run_heat_solver(float* d_u0, float* d_u1,
                     int N, float lambda, int steps,
                     cudaStream_t stream = 0);
