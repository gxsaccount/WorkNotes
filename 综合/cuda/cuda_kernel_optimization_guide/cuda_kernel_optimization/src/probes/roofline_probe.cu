// roofline 需要的四个实测值：FP32 FMA 峰值、全局内存读取带宽（显存 / L2）、shared memory 读取带宽。
// 对应文档 2.2 节的图 2-1、图 2-2。
//
// 编译（-arch 换成目标设备的计算能力）：
//   nvcc -O3 -arch=sm_80 roofline_probe.cu -o roofline_probe
// 运行：
//   ./roofline_probe
#include <cstdio>
#include <initializer_list>

#include <cuda_runtime.h>

#define CK(x)                                                                  \
  do {                                                                         \
    cudaError_t e = (x);                                                       \
    if (e != cudaSuccess) {                                                    \
      printf("CUDA error %s at %d\n", cudaGetErrorString(e), __LINE__);        \
      return 1;                                                                \
    }                                                                          \
  } while (0)

// 带宽斜线上的点：每读 1 个 float（4 字节）做 NF 次 FMA，算术强度 I = 2 × NF ÷ 4 FLOP / Byte。
// NF 小的时候受显存带宽限制，NF 大的时候受算力限制。
template <int NF>
__global__ void slope_point(const float4* __restrict__ a, size_t n4, int iters, float* out) {
  float acc = 0.0f;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  float k = 1.0000001f, one = 1.0f;
  for (int it = 0; it < iters; ++it) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n4; i += stride) {
      float4 v = __ldg(a + i);
      float x = v.x, y = v.y, z = v.z, w = v.w;
#pragma unroll
      for (int j = 0; j < NF; ++j) {
#define F(x) asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x) : "f"(k), "f"(one))
        F(x);
        F(y);
        F(z);
        F(w);
#undef F
      }
      acc += (x + y) + (z + w);
    }
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}

// FP32 峰值：每个线程 8 条互相独立的 FMA 链，用 PTX 写出，避免编译器改写。
__global__ void fma_peak(float* out, int iters, float a) {
  float x0 = threadIdx.x * 1e-6f, x1 = x0 + 0.1f, x2 = x0 + 0.2f, x3 = x0 + 0.3f;
  float x4 = x0 + 0.4f, x5 = x0 + 0.5f, x6 = x0 + 0.6f, x7 = x0 + 0.7f;
  float one = 1.0f;
  for (int i = 0; i < iters; ++i) {
#define F(x) asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x) : "f"(a), "f"(one))
    F(x0);
    F(x1);
    F(x2);
    F(x3);
    F(x4);
    F(x5);
    F(x6);
    F(x7);
#undef F
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
}

// 全局内存只读带宽：每个线程每次读 ILP 个相邻的 float4，相邻线程读相邻地址。ILP 是每个线程同时发出的读取数。
template <int ILP>
__global__ void read_bw(const float4* __restrict__ a, size_t n4, int iters, float* out) {
  float acc = 0.0f;
  size_t stride = (size_t)gridDim.x * blockDim.x * ILP;
  for (int it = 0; it < iters; ++it) {
    float s = 0.0f;
    for (size_t i = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) * ILP; i + ILP <= n4; i += stride) {
      float4 v[ILP];
#pragma unroll
      for (int j = 0; j < ILP; ++j) {
        v[j] = __ldg(a + i + j);
      }
#pragma unroll
      for (int j = 0; j < ILP; ++j) {
        s += ((v[j].x + v[j].y) + (v[j].z + v[j].w)) * (1.0f + j * 1e-6f);
      }
    }
    acc += s;
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}

// shared memory 读取带宽：每个线程每次读 1 个 float4，相邻线程读相邻的 float4（没有 bank 冲突）。
__global__ void smem_bw(int iters, unsigned long long* cycles, float* out) {
  __shared__ float4 s[2048];  // 8192 个字
  for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
    s[i] = make_float4((float)i, 1.0f, 2.0f, 3.0f);
  }
  __syncthreads();
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  int base = threadIdx.x & (blockDim.x - 1);
  long long t0 = clock64();
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float4 v = s[(base + j * blockDim.x + i * 5) & 2047];
      float t = (v.x + v.y) + (v.z + v.w);
      if (j % 4 == 0) {
        a0 += t;
      } else if (j % 4 == 1) {
        a1 += t;
      } else if (j % 4 == 2) {
        a2 += t;
      } else {
        a3 += t;
      }
    }
  }
  cycles[blockIdx.x] = (unsigned long long)(clock64() - t0);
  out[blockIdx.x * blockDim.x + threadIdx.x] = (a0 + a1) + (a2 + a3);
}

// 取 6 次中的最小耗时（毫秒）。
template <typename F>
float time_ms(F launch) {
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  float best = 1e30f;
  for (int r = 0; r < 6; ++r) {
    launch();
    cudaDeviceSynchronize();
    cudaEventRecord(e0);
    launch();
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    if (ms < best) {
      best = ms;
    }
  }
  return best;
}

int main() {
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, 0);
  printf("device=%s SM=%d clock=%.0f MHz L2=%d MB\n", prop.name, prop.multiProcessorCount,
         prop.clockRate / 1000.0, (int)(prop.l2CacheSize >> 20));

  // 1) FP32 FMA 峰值
  {
    int blocks = prop.multiProcessorCount * 8, threads = 128, iters = 20000;
    float* out;
    cudaMalloc(&out, blocks * threads * 4);
    cudaMemset(out, 0, blocks * threads * 4);
    float ms = time_ms([&]() { fma_peak<<<blocks, threads>>>(out, iters, 1.0000001f); });
    cudaDeviceSynchronize();
    double flop = (double)blocks * threads * iters * 8 * 2;
    double tf = flop / (ms * 1e-3) / 1e12;
    printf("FP32 FMA: measured=%.3f TFLOPS\n", tf);
    cudaFree(out);
  }

  // 2) 全局内存读取带宽：1 GB（远大于 L2）与 4 MB（可以放在 L2 内）
  {
    int threads = 256;
    int blocks = prop.multiProcessorCount * 8;  // 每个 SM 2048 个线程
    float* out;
    cudaMalloc(&out, blocks * threads * 4);
    for (int mb : {1024, 4}) {
      size_t bytes = (size_t)mb << 20;
      int iters = mb == 1024 ? 4 : 100;
      size_t n4 = bytes / 16;
      float4* a;
      cudaMalloc(&a, bytes);
      cudaMemset(a, 1, bytes);
      float m1 = time_ms([&]() { read_bw<1><<<blocks, threads>>>(a, n4, iters, out); });
      float m2 = time_ms([&]() { read_bw<2><<<blocks, threads>>>(a, n4, iters, out); });
      float m3 = time_ms([&]() { read_bw<3><<<blocks, threads>>>(a, n4, iters, out); });
      float m4 = time_ms([&]() { read_bw<4><<<blocks, threads>>>(a, n4, iters, out); });
      cudaDeviceSynchronize();
      printf("read %d MB: ILP1=%.0f ILP2=%.0f ILP3=%.0f ILP4=%.0f GB/s\n", mb,
             (double)bytes * iters / (m1 * 1e-3) / 1e9, (double)bytes * iters / (m2 * 1e-3) / 1e9,
             (double)bytes * iters / (m3 * 1e-3) / 1e9, (double)bytes * iters / (m4 * 1e-3) / 1e9);
      cudaFree(a);
    }
    cudaFree(out);
  }

  // 3) 斜线段、水平线段上的点：重复读 1 GB 数据（远大于 L2），每个数做 NF 次 FMA
  {
    int threads = 256;
    int blocks = prop.multiProcessorCount * 8;
    float* out;
    cudaMalloc(&out, blocks * threads * 4);
    size_t bytes = (size_t)1024 << 20, n4 = bytes / 16;
    int iters = 4;
    float4* a;
    cudaMalloc(&a, bytes);
    cudaMemset(a, 1, bytes);
    float ms1 = time_ms([&]() { slope_point<1><<<blocks, threads>>>(a, n4, iters, out); });
    float ms2 = time_ms([&]() { slope_point<2><<<blocks, threads>>>(a, n4, iters, out); });
    float ms4 = time_ms([&]() { slope_point<4><<<blocks, threads>>>(a, n4, iters, out); });
    float ms8 = time_ms([&]() { slope_point<8><<<blocks, threads>>>(a, n4, iters, out); });
    float ms16 = time_ms([&]() { slope_point<16><<<blocks, threads>>>(a, n4, iters, out); });
    float ms32 = time_ms([&]() { slope_point<32><<<blocks, threads>>>(a, n4, iters, out); });
    float ms128 = time_ms([&]() { slope_point<128><<<blocks, threads>>>(a, n4, iters, out); });
    cudaDeviceSynchronize();
    const float ms_all[] = {ms1, ms2, ms4, ms8, ms16, ms32, ms128};
    const int nf_all[] = {1, 2, 4, 8, 16, 32, 128};
    for (int q = 0; q < 7; ++q) {
      double flop = (double)bytes / 4 * nf_all[q] * 2 * iters;
      printf("slope point: FMA per number=%d  I=%.1f  P=%.3f TFLOPS  read=%.0f GB/s\n", nf_all[q], nf_all[q] / 2.0,
             flop / (ms_all[q] * 1e-3) / 1e12, (double)bytes * iters / (ms_all[q] * 1e-3) / 1e9);
    }
    cudaFree(a);
    cudaFree(out);
  }

  // 4) 设备内拷贝带宽（读 + 写）
  {
    size_t bytes = (size_t)1024 << 20;
    char *a, *b;
    cudaMalloc(&a, bytes);
    cudaMalloc(&b, bytes);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaMemcpy(b, a, bytes, cudaMemcpyDeviceToDevice);
    cudaEventRecord(e0);
    cudaMemcpy(b, a, bytes, cudaMemcpyDeviceToDevice);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    printf("device-to-device copy 1 GB: (read+write)=%.0f GB/s\n", 2.0 * bytes / (ms * 1e-3) / 1e9);
    cudaFree(a);
    cudaFree(b);
  }

  // 5) shared memory 读取带宽，每个 SM 1 个 block
  for (int threads : {128, 256, 512, 1024}) {
    int blocks = prop.multiProcessorCount, iters = 20000;
    unsigned long long* cyc;
    float* out;
    cudaMalloc(&cyc, blocks * 8);
    cudaMalloc(&out, blocks * threads * 4);
    smem_bw<<<blocks, threads>>>(100, cyc, out);
    cudaDeviceSynchronize();
    float ms = time_ms([&]() { smem_bw<<<blocks, threads>>>(iters, cyc, out); });
    unsigned long long* hc = new unsigned long long[blocks];
    cudaMemcpy(hc, cyc, blocks * 8, cudaMemcpyDeviceToHost);
    double bytes_per_block = (double)threads * 16 * 8 * iters;
    double sum = 0;
    unsigned long long mx = 0;
    for (int i = 0; i < blocks; ++i) {
      sum += bytes_per_block / (double)hc[i];
      if (hc[i] > mx) {
        mx = hc[i];
      }
    }
    printf("smem read threads/block=%d: bytes/cycle/SM avg=%.1f whole-kernel=%.0f GB/s\n", threads,
           sum / blocks, (double)blocks * bytes_per_block / (ms * 1e-3) / 1e9);
    cudaFree(cyc);
    cudaFree(out);
    delete[] hc;
  }
  printf("last error: %s\n", cudaGetErrorString(cudaGetLastError()));
  return 0;
}
