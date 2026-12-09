# Packed int8 neural network inference

The 784 → 64 → 10 MNIST network uses the original exported weights, biases, and integer requantization. Both dense layers now compute four output neurons together. Packing the weights once lets the inner loops reuse each input load across the four neurons.

| Target | Dense implementation |
|---|---|
| Raspberry Pi 5 | AArch64 NEON lane `SDOT`. Each accumulator lane holds one output neuron, and four independent accumulators process 16 inputs per iteration. |
| Raspberry Pi Zero 2 W | ARMv7 NEON widening multiply and multiply-accumulate. The two products in a lane fit in signed 16 bits because activations are in `[0, 127]`. The kernel accumulates the widened pairs in 32 bits. |
| Raspberry Pi Pico 2 | Thumb-2 `SMLAD` on pre-expanded halfword pairs. The inner loop and 101,888 bytes of packed weights are in SRAM. Each 32-bit accumulator holds one neuron. |

The last two output neurons in the packed representation are zero-padded, and the public inference function returns the original ten class scores. Call `mnist_nn_prepare()` once before inference or starting worker threads.

## Results

Median seconds over three full passes, shown as original → packed (speedup).

| Board | One core | Two cores | Three cores | Four cores |
|---|---:|---:|---:|---:|
| Pi 5 | 0.0449 → 0.0127 (3.55×) | 0.0234 → 0.0073 (3.20×) | 0.0160 → 0.0052 (3.08×) | 0.0122 → 0.0042 (2.93×) |
| Pi Zero 2 W | 0.5274 → 0.2668 (1.98×) | 0.2669 → 0.1368 (1.95×) | 0.1805 → 0.0930 (1.94×) | 0.1360 → 0.0706 (1.93×) |
| Pico 2 | 33.0913 → 4.2834 (7.73×) | 17.5731 → 2.4589 (7.15×) | — | — |

All 10,000 labels and 100,000 integer class scores matched the reference in each optimized run. Accuracy was **97.57%** on each board.

Tested Pico UF2 SHA-256 `80e7396185d3610191c8efd5f3d8b760076fb0ffaf38fc345463c3a015654e8c`.

- Pi 5 original · [1–2 cores](results/pi5-base.json) · [3–4 cores](results/pi5-base-cores-3-4.json)
- Pi 5 packed · [1–2 cores](results/pi5-fast.json) · [3–4 cores](results/pi5-fast-cores-3-4.json)
- Pi Zero 2 W original · [1–2 cores](results/pi-zero2-w-base.json) · [3–4 cores](results/pi-zero2-w-base-cores-3-4.json)
- Pi Zero 2 W packed · [1–2 cores](results/pi-zero2-w-fast.json) · [3–4 cores](results/pi-zero2-w-fast-cores-3-4.json)
- Pico 2 · [original](../full-mnist-int8/results/pico2.json) · [packed](results/pico2.json)

## Benchmark setup

The run uses [the full 10,000-image harness](../full-mnist-int8/README.md), with three passes for each core count and 128-image batches. Each Linux Pi ran the original and packed kernels in the same session. The Pico baseline comes from the earlier run with the same model, clock, and protocol. Timing includes per-image input quantization, both layers, class selection, and worker synchronization. Weight packing, file loading, USB, and score verification are outside the timed region.

## Build

On a Linux Pi, use the existing flags for its Cortex-A76 or Cortex-A53 CPU. The optional `KNN5_LIBC_HEADERS` setting remains available for the Pi 5.

```sh
MNIST_INT8_FAST=1 experiments/pi-linux-int8/build.sh ./full-fast experiments/full-mnist-int8/linux_benchmark.c
./full-fast /path/to/assets/images.u8 > /path/to/linux-fast.capture
python3 experiments/full-mnist-int8/capture.py linux /path/to/linux-fast.capture /path/to/assets /path/to/linux-fast.json
```

Build the original Linux kernel with the same command and no `MNIST_INT8_FAST` setting. Pass `3 4` after the images path to select the three- and four-core runs.

On the Pico 2, flash [the tested UF2](pico2_fast_mnist_int8.uf2) or build it with Pico SDK 2.3.0 and the same ARM GNU toolchain as the original benchmark.

```sh
cmake -S experiments/full-mnist-int8 -B build/full-mnist-fast -DPICO_BOARD=pico2 -DCMAKE_BUILD_TYPE=Release -DMNIST_INT8_FAST=ON
cmake --build build/full-mnist-fast
python3 experiments/full-mnist-int8/capture.py pico /dev/cu.usbmodemXXXX /path/to/assets /path/to/pico2-fast.json
```
