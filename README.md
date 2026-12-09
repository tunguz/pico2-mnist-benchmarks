# MNIST inference on Raspberry Pi Pico 2

Exact `uint8` 5-NN in C and Thumb-2, plus a 784 → 64 → 10 `int8` neural network trained on all 60,000 MNIST training images. The repository includes source code, the six tested UF2 builds, and raw per-image timings and predictions.

## 128-image comparison across boards

Every row uses the first 128 images of the official MNIST test split. Times are median batch inference times and exclude data loading and model fitting. The kNN rows for the Pi 5 and Pi Zero 2 W use their fastest recorded assembly configuration on one pinned core. The network rows use an identical set of quantized weights on all three boards.

| Board | Model | Training images | Cores | Inference time (s) | Accuracy |
|---|---|---:|---:|---:|---:|
| Pi 5 | NEON `uint8` kNN, prepared norms | 60,000 | 1 | 0.0298 | 126/128 (98.44%) |
| Pi 5 | `int8` neural network | 60,000 | 1 | 0.000574 | 127/128 (99.22%) |
| Pi 5 | `int8` neural network | 60,000 | 2 | 0.000296 | 127/128 (99.22%) |
| Pi Zero 2 W | NEON `uint8` kNN, prepared norms | 60,000 | 1 | 2.0060 | 126/128 (98.44%) |
| Pi Zero 2 W | `int8` neural network | 60,000 | 1 | 0.006730 | 127/128 (99.22%) |
| Pi Zero 2 W | `int8` neural network | 60,000 | 2 | 0.003400 | 127/128 (99.22%) |
| Pico 2 | `int8` neural network | 60,000 | 1 | 0.4251 | 127/128 (99.22%) |
| Pico 2 | `int8` neural network | 60,000 | 2 | 0.2263 | 127/128 (99.22%) |
| Pico 2 | Thumb-2 `uint8` kNN, SRAM | 500 | 1 | 0.6862 | 107/128 (83.59%) |
| Pico 2 | Thumb-2 `uint8` kNN, SRAM | 500 | 2 | 0.3729 | 107/128 (83.59%) |
| Pico 2 | Thumb-2 `uint8` kNN, flash | 4,000 | 1 | 10.9645 | 114/128 (89.06%) |
| Pico 2 | Thumb-2 `uint8` kNN, flash | 4,000 | 2 | 16.5171 | 114/128 (89.06%) |

For kNN, the training count is the number of stored images searched at inference. For the neural network, it is the number of images used to learn its weights on the Mac. In both core configurations, each Linux Pi matched the Pico 2 on every prediction and all 1,280 integer class scores.

[Pi 5 benchmark report](https://github.com/tunguz/pi-5-mnist-knn/blob/93c72c0d64c18bd720f8b24360501bb92144b5c1/reports/gemini-neon4.md) · [Pi Zero 2 W raw timings](https://github.com/tunguz/pi-zero2-mnist-knn/blob/832bbfc04e047a159572215ed01f673f1b35c812/reports/data/zero2-assembly-refresh/assembly-inference.json) · [Pico 2 kNN results](experiments/pico2-mnist-knn-multicore/results.json) · [Pico 2 network results](experiments/pico2-mnist-int8-multicore/results.json) · [Linux int8 benchmark and raw timings](experiments/pi-linux-int8/README.md)

## Full 10,000-image int8 comparison

Median inference time over three full passes with the same exported int8 model and the same 10,000 test images. Times sum the 79 timed batches per pass. The values in parentheses show speedup over one core on the same board. File loading, USB transfers to the Pico 2, and verification are outside the timer.

| Board | Training images | One core (s) | Two cores (s) | Three cores (s) | Four cores (s) | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Pi 5 | 60,000 | 0.0450 | 0.0234 (1.92×) | 0.0161 (2.80×) | 0.0126 (3.58×) | 9,757/10,000 (97.57%) |
| Pi Zero 2 W | 60,000 | 0.5641 | 0.2865 (1.97×) | 0.1919 (2.94×) | 0.1683 (3.35×) | 9,757/10,000 (97.57%) |
| Pico 2 | 60,000 | 33.0913 | 17.5731 (1.88×) | — | — | 9,757/10,000 (97.57%) |

All three boards produced identical labels and integer class scores for every test image at every measured core count.

[Benchmark method and firmware](experiments/full-mnist-int8/README.md) · Pi 5 raw results [1–2 cores](experiments/full-mnist-int8/results/pi5.json) and [3–4 cores](experiments/full-mnist-int8/results/pi5-cores-3-4.json) · Pi Zero 2 W raw results [1–2 cores](experiments/full-mnist-int8/results/pi-zero2-w.json) and [3–4 cores](experiments/full-mnist-int8/results/pi-zero2-w-cores-3-4.json) · [Pico 2 raw results](experiments/full-mnist-int8/results/pico2.json)

## Thumb-2 kNN on one and two cores

Median batch wall time over three runs of the same 128 held-out MNIST images at 150 MHz. A speedup below 1× means the two-core run took longer.

| Training images | Training storage | One core | Two cores | Two-core speedup | Accuracy in both modes |
|---:|---|---:|---:|---:|---:|
| 500 | Flash | 2.0391 s | 2.9577 s | 0.69× | 107/128 (83.59%) |
| 500 | SRAM | 0.6862 s | 0.3729 s | 1.84× | 107/128 (83.59%) |
| 4,000 | Flash | 10.9645 s | 16.5171 s | 0.66× | 114/128 (89.06%) |

Two cores helped with the SRAM training set. Both flash-backed kNN cases took longer with two cores. Every one- and two-core prediction agreed with the independent NumPy reference.

[kNN multicore report](experiments/pico2-mnist-knn-multicore/README.md) · [Raw kNN results](experiments/pico2-mnist-knn-multicore/results.json)

## Int8 network on one and two cores vs. fastest Thumb-2 kNN

Median batch wall time over seven runs on the same board and the same 128 images. The network's 49.9 KiB of weights and biases stayed in flash. The fastest kNN setup used 500 training images in SRAM and two cores. The firmware reran that baseline alongside the network.

| Model | Training images | Cores | Time for 128 images | Images/s | Accuracy |
|---|---:|---:|---:|---:|---:|
| Int8 neural network | 60,000 | 1 | 0.4251 s | 301.1 | 127/128 (99.22%) |
| Int8 neural network | 60,000 | 2 | 0.2263 s | 565.7 | 127/128 (99.22%) |
| Thumb-2 kNN in SRAM | 500 | 2 | 0.3730 s | 343.2 | 107/128 (83.59%) |

The two-core network ran **1.88× faster** than the one-core network and **1.65× faster** than the two-core SRAM kNN. The network’s predicted labels matched across core counts. All 1,280 integer class scores from the Pico matched the Mac reference exactly.

[Network multicore report](experiments/pico2-mnist-int8-multicore/README.md) · [Raw network results](experiments/pico2-mnist-int8-multicore/results.json)

## Source, firmware, and results

| Experiment | Source and method | Tested firmware | Raw results |
|---|---|---|---|
| C kNN baseline | [Project](experiments/pico2-mnist-knn/README.md) | [UF2](experiments/pico2-mnist-knn/pico2_mnist_knn.uf2) | [JSON](experiments/pico2-mnist-knn/results.json) |
| C vs. Thumb-2 kNN | [Project](experiments/pico2-mnist-knn-thumb2/README.md) | [UF2](experiments/pico2-mnist-knn-thumb2/pico2_mnist_knn_thumb2.uf2) | [JSON](experiments/pico2-mnist-knn-thumb2/results.json) |
| Thumb-2 kNN worker scaling | [Project](experiments/pico2-mnist-knn-multicore/README.md) | [UF2](experiments/pico2-mnist-knn-multicore/pico2_mnist_knn_multicore.uf2) | [JSON](experiments/pico2-mnist-knn-multicore/results.json) |
| Int8 network training and one-core comparison | [Project](experiments/pico2-mnist-int8-network/README.md) | [UF2](experiments/pico2-mnist-int8-network/pico2_mnist_int8_network.uf2) | [JSON](experiments/pico2-mnist-int8-network/results.json) |
| Int8 network worker scaling and fastest kNN comparison | [Project](experiments/pico2-mnist-int8-multicore/README.md) | [UF2](experiments/pico2-mnist-int8-multicore/pico2_mnist_int8_multicore.uf2) | [JSON](experiments/pico2-mnist-int8-multicore/results.json) |
| Full 10,000-image int8 comparison across all three boards | [Project](experiments/full-mnist-int8/README.md) | [UF2](experiments/full-mnist-int8/pico2_full_mnist_int8.uf2) | [JSON](experiments/full-mnist-int8/results) |

The individual reports include the timing setup and build commands. Raw results include per-query timings, predictions, and where measured, executing core IDs and network class scores.

## Run on a Pico 2

To use a tested build, hold BOOTSEL while connecting the Pico 2, then copy the chosen UF2 onto the `RP2350` volume. After it reboots, use the experiment’s `capture_benchmark.py` to run the benchmark over USB serial. [UF2 SHA-256 checksums](firmware.sha256)

To build from source, use the Pico SDK 2.3.0 with TinyUSB, Arm GNU Toolchain 14.2.Rel1, CMake, and the Keras MNIST archive. The project READMEs document the required Python packages. The neural network training script and the exported weights are in the [one-core network project](experiments/pico2-mnist-int8-network). [Keras MNIST dataset](https://keras.io/api/datasets/mnist/)

The embedded MNIST images are attributed to Yann LeCun and Corinna Cortes under CC BY-SA 3.0. [Data and firmware notices](notices/README.md)
