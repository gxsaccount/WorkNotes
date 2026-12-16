#!/bin/sh
# 编译源码包里的全部程序，在本目录下生成可执行文件和 build_*.log。
#
# 用法：
#   ./build.sh                  只编译不依赖 CUTLASS 的程序
#   ./build.sh <CUTLASS 根目录>  再编译 gemm_cute 和 gemm_cutlass（文档中的结果用的是 CUTLASS 3.5.1）
# 环境变量 NVCC 指定编译器（默认取 PATH 里的 nvcc，找不到时用 /usr/local/cuda/bin/nvcc），
# ARCH 指定计算能力（默认 sm_80，Orin 为 sm_87）。
set -u
NVCC=${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}
if [ ! -x "$NVCC" ]; then
  echo "找不到 nvcc：$NVCC，请用环境变量 NVCC 指定"
  exit 1
fi
ARCH=${ARCH:-sm_80}
CUTLASS=${1:-}
FLAGS="-O3 -std=c++17 -arch=$ARCH"

build() {
  name=$1
  src=$2
  libs=$3
  shift 3
  echo "编译 $name"
  # shellcheck disable=SC2086
  $NVCC $FLAGS "$@" "$src" -o "$name" $libs > "build_${name}.log" 2>&1
  if [ $? != 0 ]; then
    echo "编译失败：$name，见 build_${name}.log"
    exit 1
  fi
}

build gemm_bench gemm_bench.cu -lcublas -lineinfo --ptxas-options=-v
build gemm_config_check gemm_config_check.cu -lcublas
build roofline_probe probes/roofline_probe.cu ""
build smem_bank_probe probes/smem_bank_probe.cu ""

if [ -z "$CUTLASS" ]; then
  echo "没有指定 CUTLASS 根目录，跳过 gemm_cute 和 gemm_cutlass"
  exit 0
fi
if [ ! -f "$CUTLASS/include/cutlass/cutlass.h" ]; then
  echo "找不到 $CUTLASS/include/cutlass/cutlass.h"
  exit 1
fi
build gemm_cute gemm_cute.cu -lcublas "-I$CUTLASS/include"
build gemm_cutlass gemm_cutlass.cu -lcublas "-I$CUTLASS/include" "-I$CUTLASS/tools/util/include"
echo "全部编译完成"
