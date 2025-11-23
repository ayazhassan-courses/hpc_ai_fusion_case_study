
### 2.3 Simple `CMakeLists.txt`

#```cmake
cmake_minimum_required(VERSION 3.18)
project(hpc_ai_fusion LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CUDA_STANDARD 14)

set(SOURCES
    src/main.cu
    src/heat_solver.cu
    src/mlp_inference.cu)

include_directories(include)

add_executable(hpc_ai_fusion ${SOURCES})

set_target_properties(hpc_ai_fusion PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON)
