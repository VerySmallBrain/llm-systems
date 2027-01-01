// Runs the CUDA C that tinygrad generates on a CPU, to check its results without a GPU.
// Every GPU thread of a block is one real thread, and the blocks run one after another.
// It says nothing about speed, and it is not a model of a GPU's memory or scheduling.
#pragma once
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>
using std::sqrt; using std::exp2; using std::log2; using std::sin; using std::trunc;

struct dim3 { unsigned x = 1, y = 1, z = 1; };
static thread_local dim3 threadIdx, blockIdx;
static thread_local unsigned tid;                              // the thread's number in its block
static std::barrier<>* block_barrier;                          // __syncthreads()
static std::vector<std::unique_ptr<std::barrier<>>> warp_barrier;  // one for each group of 32 threads
static std::atomic<long> n_sync{0}, n_mma{0};
static inline void __syncthreads() { n_sync++; block_barrier->arrive_and_wait(); }

#define __global__
#define __device__ static
#define __forceinline__ inline
#define __launch_bounds__(n)
#define __shared__ static                                      // one copy for all threads of the block
#define __align__(n) __attribute__((aligned(n)))

// 16-bit types. Compile with -fexcess-precision=16, so that every operation is rounded to 16 bits, as on a GPU.
typedef _Float16 half;
typedef __bf16 nv_bfloat16;
#define VEC(T, N) struct N##2 { T x, y; }; struct N##4 { T x, y, z, w; }; \
  static inline N##2 make_##N##2(T x, T y) { return {x, y}; } static inline N##4 make_##N##4(T x, T y, T z, T w) { return {x, y, z, w}; }
VEC(float, float) VEC(int, int) VEC(unsigned, uint) VEC(long, long) VEC(unsigned long, ulong)
struct half2 { half x, y; }; static inline half2 make_half2(half x, half y) { return {x, y}; }
struct nv_bfloat162 { nv_bfloat16 x, y; }; static inline nv_bfloat162 make_nv_bfloat162(nv_bfloat16 x, nv_bfloat16 y) { return {x, y}; }
static inline float __int_as_float(int i) { float f; memcpy(&f, &i, 4); return f; }
#define FN16(T) static inline T hsqrt(T x) { return (T)std::sqrt((float)x); } static inline T hexp2(T x) { return (T)std::exp2((float)x); } \
  static inline T hrcp(T x) { return (T)(1.0f / (float)x); } static inline T htrunc(T x) { return (T)std::trunc((float)x); } \
  static inline T hsin(T x) { return (T)std::sin((float)x); } static inline T hlog2(T x) { return (T)std::log2((float)x); }
FN16(half) FN16(nv_bfloat16)

// mma.sync.aligned.m16n8k16.row.col: the 32 threads of a warp put their pieces of A (16 x 16) and B (16 x 8) together,
// multiply, and each adds its own 4 numbers of the 16 x 8 product to c. Thread t holds rows t/4 and t/4 + 8 of A and C.
template <class T> struct Pieces { T a[8], b[4]; };
template <class T> static inline void mma_m16n8k16(const T* a, const T* b, float* c) {
  static Pieces<T> p[32][32];
  unsigned w = tid / 32, t = tid % 32; n_mma++;
  memcpy(p[w][t].a, a, sizeof(T) * 8); memcpy(p[w][t].b, b, sizeof(T) * 4);
  warp_barrier[w]->arrive_and_wait();
  auto A = [&](int i, int k) -> float { return (float)p[w][(i % 8) * 4 + (k % 8) / 2].a[(i / 8 + k / 8 * 2) * 2 + k % 2]; };
  auto B = [&](int k, int j) -> float { return (float)p[w][j * 4 + (k % 8) / 2].b[k / 8 * 2 + k % 2]; };
  int m = t / 4, n = 2 * (t % 4), row[4] = {m, m, m + 8, m + 8}, col[4] = {n, n + 1, n, n + 1};
  float out[4];
  for (int q = 0; q < 4; q++) { float s = c[q]; for (int k = 0; k < 16; k++) s += A(row[q], k) * B(k, col[q]); out[q] = s; }
  warp_barrier[w]->arrive_and_wait();
  memcpy(c, out, 16);
}

// grid: how many blocks. block: how many threads in each.
template <class F> static void launch(const unsigned* grid, const unsigned* block, F body) {
  unsigned nt = block[0] * block[1] * block[2];
  std::barrier<> all(nt); block_barrier = &all; warp_barrier.clear();
  for (unsigned w = 0; w * 32 < nt; w++) warp_barrier.push_back(std::make_unique<std::barrier<>>(nt - w * 32 < 32 ? nt - w * 32 : 32));
  std::vector<std::thread> ts;
  for (unsigned t = 0; t < nt; t++) ts.emplace_back([&, t] {
    tid = t; threadIdx = {t % block[0], t / block[0] % block[1], t / (block[0] * block[1])};
    for (unsigned z = 0; z < grid[2]; z++) for (unsigned y = 0; y < grid[1]; y++) for (unsigned x = 0; x < grid[0]; x++) {
      blockIdx = {x, y, z}; body(); all.arrive_and_wait();
    }
  });
  for (auto& t : ts) t.join();
}
