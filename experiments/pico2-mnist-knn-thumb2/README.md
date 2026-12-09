# Thumb-2 MNIST 5-NN on Raspberry Pi Pico 2

This firmware builds the original C classifier and the Thumb-2 classifier into one UF2. Both use 28×28 `uint8` pixels, exact squared Euclidean distance, five neighbors, and uniform voting. The C benchmark functions compile to the same machine code as the earlier C-only firmware.

## Pico 2 results

Median time for the 128-image batch over three runs. The per-image columns pool all three runs.

| Training images | Storage | C batch (s) | Thumb-2 batch (s) | Speedup | C median per image (ms) | Thumb-2 median per image (ms) | Accuracy, both |
|---:|---|---:|---:|---:|---:|---:|---:|
| 500 | Flash | 6.1008 | 2.0380 | 2.99× | 47.66 | 16.08 | 107/128 (83.59%) |
| 500 | SRAM | 2.3471 | 0.6862 | 3.42× | 18.34 | 5.42 | 107/128 (83.59%) |
| 4,000 | Flash | 48.7336 | 10.9635 | 4.45× | 380.73 | 81.75 | 114/128 (89.06%) |

The C and Thumb-2 predictions matched for every image in all nine paired runs. All 2,304 timed predictions matched the NumPy reference.

[Raw results](results.json) · [USB serial log](serial.log)

### Individual batch timings

| Training images | Storage | Implementation | Run 1 (s) | Run 2 (s) | Run 3 (s) | p95 per image (ms) |
|---:|---|---|---:|---:|---:|---:|
| 500 | Flash | C | 6.1010 | 6.1008 | 6.1008 | 47.69 |
| 500 | Flash | Thumb-2 | 2.0378 | 2.0380 | 2.0381 | 19.97 |
| 500 | SRAM | C | 2.3471 | 2.3471 | 2.3471 | 18.34 |
| 500 | SRAM | Thumb-2 | 0.6862 | 0.6862 | 0.6862 | 6.73 |
| 4,000 | Flash | C | 48.7336 | 48.7336 | 48.7347 | 380.81 |
| 4,000 | Flash | Thumb-2 | 10.9630 | 10.9639 | 10.9635 | 131.39 |

## Distance kernel

The Cortex-M33 kernel loads four pixels at a time. `UXTB16` widens alternating bytes into halfword lanes, `SSUB16` computes two signed differences, and `SMLAD` squares and accumulates both differences. The scan begins with the middle 256 pixels and checks the partial sum every 32 pixels. Once that sum reaches the fifth-best distance, the remaining pixels cannot improve the candidate. The original C insertion and voting logic handles ties by training order and lower label. Unaligned input uses the scalar distance loop.

The firmware checks the assembly distance on identical rows, maximum pixel differences, differences near band boundaries, and random rows before it starts the timed cases. Each fixture exercises five cutoff values. The capture script checks every recorded prediction against the independent NumPy top-five reference.

## Method

One Cortex-M33 core at 150 MHz, with both implementations in the same firmware. The test set is the first 128 official MNIST test images. The 4,000-image model contains 400 images per class, and the same class-balanced 500-image subset is used for flash and SRAM. Each case runs three times after a warm-up query. The firmware alternates implementation order and times predictions with the Pico's hardware microsecond timer. Data copying and USB output are outside the timed region. [Dataset indices and expected labels](reference.json)

## Build and run

Use Pico SDK 2.3.0 with TinyUSB, Arm GNU Toolchain 14.2.Rel1, CMake, and Python with NumPy and pyserial. Set `PICO_SDK_PATH` to the SDK checkout. The data generator expects the Keras MNIST NPZ with `x_train`, `y_train`, `x_test`, and `y_test`.

```sh
cmake -S . -B build -DPICO_BOARD=pico2 -DCMAKE_BUILD_TYPE=Release -DMNIST_NPZ=/path/to/mnist.npz
cmake --build build
```

Load [the comparison firmware](pico2_mnist_knn_thumb2.uf2) in BOOTSEL mode. Once the Pico exposes a USB serial port, start a run with the capture script.

```sh
python3 capture_benchmark.py /dev/cu.usbmodemXXXX reference.json rerun
```
