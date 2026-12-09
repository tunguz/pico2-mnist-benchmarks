# One- and two-core int8 MNIST inference on Pico 2

This build compares the previously trained 784 → 64 → 10 int8 network on one and two cores, and reruns the fastest Thumb-2 kNN configuration with 500 training images in SRAM and two cores. Both classifiers use the same first 128 official MNIST test images. The network was trained on all 60,000 training images, and its 51,112-byte parameter payload stays in flash in both modes. [Network training and single-core comparison](../pico2-mnist-int8-network/README.md) · [Earlier kNN scaling runs](../pico2-mnist-knn-multicore/README.md)

## Pico 2 results

Median batch wall time over seven runs of 128 images. Median image latency is measured on the core processing each image.

| Model | Training images | Cores | 128 images (s) | Images/s | Median image latency (ms) | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Int8 neural network | 60,000 | 1 | 0.4251 | 301.1 | 3.317 | 127/128 (99.22%) |
| Int8 neural network | 60,000 | 2 | 0.2263 | 565.7 | 3.525 | 127/128 (99.22%) |
| Thumb-2 kNN in SRAM | 500 | 2 | 0.3730 | 343.2 | 5.816 | 107/128 (83.59%) |

The network was **1.88× faster** on two cores than on one core and **1.65× faster** than the two-core SRAM kNN run. All 2,688 timed predictions matched their host references, and every integer network class score matched exactly in the separate two-core check.

[Raw timings, core assignments, labels, and class scores](results.json) · [USB log](serial.log)

## Method

The Pico 2 runs at 150 MHz. Core 0 handles all 128 images in the one-core case. In both two-core cases, core 0 handles the even-numbered test indices and core 1 the odd-numbered indices. Each core runs one warm-up prediction before each timed pass. Batch wall time includes dispatch and waiting for core 1. It excludes data copies, serial output, and the separate score verification pass. Seven rounds rotate the order of the three cases.

The capture records the actual executing core for every image and checks each predicted label against its independent NumPy reference. A separate verification pass computes all 10 integer network scores for each of the 128 images across both cores. [Network reference](model/nn_reference.json) · [kNN reference](knn_reference.json)

## Reproduce

Use Pico SDK 2.3.0 with TinyUSB, Arm GNU Toolchain 14.2.Rel1, CMake, and Python with NumPy and pyserial. Set `PICO_SDK_PATH` to the SDK checkout and point the CMake configuration to the Keras MNIST archive.

```sh
cmake -S . -B build -DPICO_BOARD=pico2 -DCMAKE_BUILD_TYPE=Release -DMNIST_NPZ=/path/to/mnist.npz
cmake --build build
```

Load [the multicore benchmark UF2](pico2_mnist_int8_multicore.uf2) in BOOTSEL mode. After the Pico exposes USB serial, start the benchmark from this directory.

```sh
python3 capture_benchmark.py /dev/cu.usbmodemXXXX knn_reference.json model/nn_reference.json rerun
```
