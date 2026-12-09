#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  printf '%s\n' "Usage: $0 OUTPUT_BINARY [BENCHMARK_SOURCE]" >&2
  exit 2
fi
source_dir=$(cd "$(dirname "$0")" && pwd)
model="$source_dir/../pico2-mnist-int8-network"

case "$(uname -m)" in
  aarch64) arch=(-mcpu=cortex-a76) ;;
  armv7l)  arch=(-mcpu=cortex-a53 -mfpu=neon-vfpv4 -mfloat-abi=hard) ;;
  *) printf '%s\n' "Use a Pi 5 with AArch64 Linux or a Pi Zero 2 W with ARMv7 Linux." >&2; exit 2 ;;
esac

flags=(-std=c11 -O3 -Wall -Wextra -Werror -pthread "${arch[@]}" -I"$model" -I"$model/model")
benchmark_source="${2:-"$source_dir/benchmark.c"}"
if [[ ${MNIST_INT8_FAST:-0} == 1 ]]; then
  fast="$source_dir/../fast-mnist-int8"
  flags+=(-DMNIST_INT8_FAST)
  sources=("$benchmark_source" "$fast/neon_dense.c" "$fast/mnist_int8_fast.c")
else
  sources=("$benchmark_source" "$source_dir/nn_dot_neon.c" "$model/mnist_int8.c")
fi
if [[ -n ${KNN5_LIBC_HEADERS:-} ]]; then
  # Use extracted libc6-dev files when the AArch64 host lacks development headers.
  include="$KNN5_LIBC_HEADERS/usr/include"
  startup="$KNN5_LIBC_HEADERS/usr/lib/aarch64-linux-gnu"
  gcc "${flags[@]}" -isystem "$include/aarch64-linux-gnu" -isystem "$include" -nostdlib \
    "$startup/Scrt1.o" "$startup/crti.o" "$(gcc -print-file-name=crtbeginS.o)" "${sources[@]}" \
    -l:libc.so.6 "$startup/libc_nonshared.a" -lgcc "$(gcc -print-file-name=crtendS.o)" "$startup/crtn.o" -o "$1"
else
  gcc "${flags[@]}" "${sources[@]}" -o "$1"
fi
