// shared memory 访问模式与 bank 冲突：一次启动 32 个 warp，反复做同一种读取，
// 用 clock64() 测出 SM 为每条 warp 级读取平均付出的周期数。
// 对应文档 3.7 节的实测表和图 3-6。
//
// 编译（-arch 换成目标设备的计算能力）：
//   nvcc -O3 -arch=sm_80 smem_bank_probe.cu -o smem_bank_probe
// 运行：
//   ./smem_bank_probe            依次测全部 8 种模式
//   ./smem_bank_probe <模式>     只测一种，模式编号见下面的名称表

#include <cstdio>
#include <cstdlib>

constexpr int WARPS = 32;
constexpr int ITERS = 4096;
constexpr int UNROLL = 32;

__device__ __forceinline__ unsigned long long cycles_now() {
  return clock64();
}

template <int MODE>
__global__ void probe(float* out, unsigned long long* cyc) {
  __shared__ float4 s[2048];   // 8192 个字
  for (int i = threadIdx.x; i < 2048; i += 32) {
    s[i] = make_float4(i * 0.001f, i * 0.002f, i * 0.003f, i * 0.004f);
  }
  __syncthreads();
  const int tid = threadIdx.x & 31;   // warp 内的编号
  float accv[4];
  for (int q = 0; q < 4; ++q) { accv[q] = 0.0f; }
  unsigned long long t0 = cycles_now();
  for (int it = 0; it < ITERS; ++it) {
#pragma unroll
    for (int j = 0; j < UNROLL; ++j) {
      const int base = ((it + j) * 32) & 2047;   // 字偏移，32 的倍数，不改变 bank 模式
      float& acc = accv[j & 3];
      if (MODE == 0) {                            // 标量，相邻线程读相邻的字
        acc += reinterpret_cast<const float*>(s)[base + tid];
      } else if (MODE == 1) {                     // 标量，步长 4 个字（v4 读 B 的模式）
        acc += reinterpret_cast<const float*>(s)[base + tid * 4];
      } else if (MODE == 2) {                     // 标量，步长 32 个字
        acc += reinterpret_cast<const float*>(s)[base + tid * 32];
      } else if (MODE == 3) {                     // 标量，所有线程读同一个字（广播）
        acc += reinterpret_cast<const float*>(s)[base];
      } else if (MODE == 4) {                     // float4，相邻线程读相邻的 float4（v5 读 B 的模式）
        float4 v = s[(base >> 2) + tid];
        acc += v.x + v.y + v.z + v.w;
      } else if (MODE == 5) {                     // float4，下标步长 2
        float4 v = s[(base >> 2) + tid * 2];
        acc += v.x + v.y + v.z + v.w;
      } else if (MODE == 6) {                     // float4，下标步长 4（字步长 16）
        float4 v = s[(base >> 2) + tid * 4];
        acc += v.x + v.y + v.z + v.w;
      } else {                                    // float4，下标步长 32
        float4 v = s[(base >> 2) + tid * 32];
        acc += v.x + v.y + v.z + v.w;
      }
    }
  }
  unsigned long long t1 = cycles_now();
  cyc[threadIdx.x / 32 * 2] = t0;
  cyc[threadIdx.x / 32 * 2 + 1] = t1;
  out[blockIdx.x * blockDim.x + threadIdx.x] = (accv[0] + accv[1]) + (accv[2] + accv[3]);
}

template <int MODE>
void run(const char* name, int bytes) {
  float* out;
  unsigned long long* cyc;
  cudaMalloc(&out, WARPS * 32 * 4);
  cudaMalloc(&cyc, WARPS * 16);
  probe<MODE><<<1, WARPS * 32>>>(out, cyc);
  cudaError_t e = cudaDeviceSynchronize();
  if (e != cudaSuccess) {
    printf("%-34s failed: %s\n", name, cudaGetErrorString(e));
    return;
  }
  unsigned long long h[WARPS * 2];
  cudaMemcpy(h, cyc, sizeof(h), cudaMemcpyDeviceToHost);
  unsigned long long lo = ~0ULL, hi = 0;
  for (int w = 0; w < WARPS; ++w) {
    if (h[2 * w] < lo) { lo = h[2 * w]; }
    if (h[2 * w + 1] > hi) { hi = h[2 * w + 1]; }
  }
  double c = (double)(hi - lo) / (ITERS * UNROLL * WARPS);   // SM 为每条 warp 级读取平均付出的周期数
  printf("%-34s %6.2f 周期 / 次   %4d B   %6.1f B/周期\n", name, c, bytes, bytes / c);
  cudaFree(out);
  cudaFree(cyc);
}

int main(int argc, char** argv) {
  const char* names[] = {"scalar contiguous", "scalar stride 4 words", "scalar stride 32 words", "scalar broadcast",
                         "float4 contiguous", "float4 stride 2 (8 words)", "float4 stride 4 (16 words)",
                         "float4 stride 32 (128 words)"};
  const int bytes[] = {128, 128, 128, 4, 512, 512, 512, 512};
  const int first = argc > 1 ? std::atoi(argv[1]) : 0;
  const int last = argc > 1 ? first : 7;
  if (first < 0 || first > 7) {
    printf("模式编号应在 0 ~ 7 之间\n");
    return 1;
  }
  for (int m = first; m <= last; ++m) {
    switch (m) {
      case 0: run<0>(names[0], bytes[0]); break;
      case 1: run<1>(names[1], bytes[1]); break;
      case 2: run<2>(names[2], bytes[2]); break;
      case 3: run<3>(names[3], bytes[3]); break;
      case 4: run<4>(names[4], bytes[4]); break;
      case 5: run<5>(names[5], bytes[5]); break;
      case 6: run<6>(names[6], bytes[6]); break;
      default: run<7>(names[7], bytes[7]); break;
    }
  }
  printf("last error: %s\n", cudaGetErrorString(cudaGetLastError()));
  return 0;
}
