# CUDA Kernel 优化指南配套源码

配套文档：[cuda_kernel_optimization_guide.md](../../cuda_kernel_optimization_guide.md)

| 文件 | 内容 | 文档中的位置 |
|---|---|---|
| `gemm_kernels.cuh` | GEMM v0 ~ v7 的 kernel | 3.3 ~ 3.9 节 |
| `gemm_fp16_mma.cuh` | GEMM v8（`mma.sync` + `ldmatrix` + swizzle + 多级流水） | 3.10 节 |
| `gemm_bench.cu` | 测试脚手架：生成数据、与 cuBLAS 的结果比对、计时 | 3.11 节、第 7 章 |
| `gemm_config_check.cu` | v8 各配置的正确性校验 | 3.10 节 |
| `gemm_cute.cu` | 用 CuTe 实现与 v8 相同的 GEMM | 4.1 节 |
| `gemm_cutlass.cu` | 用 CUTLASS 实现同一个 GEMM | 4.2 节 |
| `probes/roofline_probe.cu` | FP32 FMA 峰值、显存 / L2 / shared memory 的读取带宽、图 2-1 中斜线段和水平线段上的实测点 | 2.2 节 |
| `probes/smem_bank_probe.cu` | 8 种 shared memory 读取模式各占的周期数 | 3.7 节 |

## 编译

需要 CUDA 11.4 或更新的版本。

```bash
./build.sh                      # 不依赖 CUTLASS 的 4 个程序
./build.sh /path/to/cutlass     # 再编译 gemm_cute、gemm_cutlass（CUTLASS 3.5.1）
```

`-arch` 默认是 `sm_80`，Orin 上用 `ARCH=sm_87 ./build.sh`。

## 运行

```bash
./gemm_bench 4096                      # 4096 x 4096 x 4096；也可以写 ./gemm_bench M N K
./gemm_config_check 512 512 64         # 校验 v8 的各个配置
./roofline_probe                       # 2.2 节的实测峰值、带宽和图 2-1 的实测点
./smem_bank_probe                      # 3.7 节的实测表；加参数 0 ~ 7 只测一种模式
./gemm_cute 4096                       # 需要 CUTLASS
./gemm_cutlass 4096                    # 需要 CUTLASS
```

文档中的数值是在 A100-SXM4-80GB 的一个 MIG 切片（14 个 SM，CUDA 11.4）上测得的。换一台设备，绝对值会不同，各版本之间的相对关系可以对照 3.2 节和 7.1 节来看。
