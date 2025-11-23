#include "mlp_inference.h"

__global__
void dense_layer(const float* __restrict__ x,
                 const float* __restrict__ W,
                 const float* __restrict__ b,
                 float* __restrict__ y,
                 int in_dim, int out_dim)
{
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= out_dim) return;

    float sum = b[o];
    for (int i = 0; i < in_dim; i++)
        sum += W[o * in_dim + i] * x[i];

    // ReLU except last layer
    y[o] = fmaxf(sum, 0.0f);
}

void run_mlp(const float* d_in,
             float* d_out,
             const Weights& W)
{
    dense_layer<<<1, 32>>>(d_in, W.d_W1, W.d_b1, W.d_h1, 4, 32);
    dense_layer<<<8, 32>>>(W.d_h1, W.d_W2, W.d_b2, d_out, 32, 256);
}
