#include <cuda_runtime.h>
#include "heat_solver.h"

__global__
void heat_step(const float* __restrict__ u_old,
               float* __restrict__ u_new,
               int N, float lambda)
{
    // TODO: implement shared memory tile + halo
}

void run_heat_solver(float* d_u0, float* d_u1,
                     int N, float lambda, int steps)
{
    dim3 block(16,16);
    dim3 grid((N+15)/16, (N+15)/16);

    for(int t=0; t<steps; t++) {
        heat_step<<<grid, block>>>(d_u0, d_u1, N, lambda);
        std::swap(d_u0, d_u1);
    }
}
