# Naive Implementation with Non-Coalesced Memory Access

Article: Lei Mao, [CUDA Matrix Multiplication Optimization](https://leimao.github.io/article/CUDA-Matrix-Multiplication-Optimization/).

Lei Mao's [`00_non_coalesced_global_memory_access.cu`](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/src/00_non_coalesced_global_memory_access.cu), with comments from the notes. Article section: [Naive Implementation with Non-Coalesced Memory Access](https://leimao.github.io/article/CUDA-Matrix-Multiplication-Optimization/#Naive-Implementation-with-Non-Coalesced-Memory-Access).

The code on this page is from [CUDA-GEMM-Optimization](https://github.com/leimao/CUDA-GEMM-Optimization) at commit `747e49b`, copyright (c) 2023 Lei Mao, used under its [MIT licence](https://github.com/VerySmallBrain/llm-systems/blob/main/LICENSE-leimao).

```cuda
#include <cuda_fp16.h>

#include "cuda_gemm.hpp"
#include "cuda_gemm_utils.hpp"

// GEMM kernel v00.
// Non-coalesced read and write from global memory.
template <typename T>
__global__ void gemm_v00(size_t m, size_t n, size_t k, T alpha, T const* A,
                         size_t lda, T const* B, size_t ldb, T beta, T* C,
                         size_t ldc)
{
    // Index of the output element
    size_t const C_row_idx{blockIdx.x * blockDim.x + threadIdx.x};
    size_t const C_col_idx{blockIdx.y * blockDim.y + threadIdx.y};

    
    // Check if the current thread updates an output element that is within range
    // Grid dims are ceilings, so there are threads that aren't active
    if (C_row_idx < m && C_col_idx < n)
    {
        T sum{static_cast<T>(0)}; // static_cast<T> avoids any ambiguity
        // lda, ldb  are the strides of matrix A, B respectively
        // ldc is the output stride of matrix C
        for (size_t k_idx{0U}; k_idx < k; ++k_idx)
        {
            sum += A[C_row_idx * lda + k_idx] * B[k_idx * ldb + C_col_idx];
        }
        C[C_row_idx * ldc + C_col_idx] =
            alpha * sum + beta * C[C_row_idx * ldc + C_col_idx];
    }
}

template <typename T>
void launch_gemm_kernel_v00(size_t m, size_t n, size_t k, T const* alpha,
                            T const* A, size_t lda, T const* B, size_t ldb,
                            T const* beta, T* C, size_t ldc,
                            cudaStream_t stream)
{
    dim3 const block_dim{32U, 32U, 1U};
    dim3 const grid_dim{
        (static_cast<unsigned int>(m) + block_dim.x - 1U) / block_dim.x,
        (static_cast<unsigned int>(n) + block_dim.y - 1U) / block_dim.y, 1U};
    gemm_v00<T><<<grid_dim, block_dim, 0U, stream>>>(m, n, k, *alpha, A, lda, B,
                                                     ldb, *beta, C, ldc);
    CHECK_LAST_CUDA_ERROR();
}

// Explicit instantiation.
template void launch_gemm_kernel_v00<float>(size_t m, size_t n, size_t k,
                                            float const* alpha, float const* A,
                                            size_t lda, float const* B,
                                            size_t ldb, float const* beta,
                                            float* C, size_t ldc,
                                            cudaStream_t stream);
template void launch_gemm_kernel_v00<double>(size_t m, size_t n, size_t k,
                                             double const* alpha,
                                             double const* A, size_t lda,
                                             double const* B, size_t ldb,
                                             double const* beta, double* C,
                                             size_t ldc, cudaStream_t stream);
template void launch_gemm_kernel_v00<__half>(size_t m, size_t n, size_t k,
                                             __half const* alpha,
                                             __half const* A, size_t lda,
                                             __half const* B, size_t ldb,
                                             __half const* beta, __half* C,
                                             size_t ldc, cudaStream_t stream);
```

“The major problem with this implementation is that `threadIdx.x`, the fastest-changing thread index within a warp, is mapped to the matrix row rather than the column. Consequently, threads in the same warp access different rows of `A` and `C` while keeping the column fixed. Since the matrices use row-major storage, these addresses are separated by the leading dimension and are therefore non-consecutive and poorly coalesced. By contrast, every thread in the warp reads the same element of `B` during each iteration, producing a broadcast access that is not negatively affected by this mapping.” (ChatGPT)

Accesses to A are not memory coalesced, nor after accesses to C. This is because thread.x is the fastest changing dimension, and this indexes rows. So threads in a warp access elements in the same column of memory, as opposed to row, hence the accesses aren’t contiguous. The accesses to B are constantly requesting the same memory address per column of output.
