#pragma once
#include <cuda_runtime.h>

struct Weights {
    float* d_W1;
    float* d_b1;
    float* d_W2;
    float* d_b2;
    float* d_h1;  // workspace for hidden layer
};

void run_mlp(const float* d_in,
             float* d_out,
             const Weights& W,
             cudaStream_t stream = 0);
