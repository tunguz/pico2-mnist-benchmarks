# One- and two-core Thumb-2 kNN on Raspberry Pi Pico 2

The Pico runs the same Thumb-2 distance, search, and voting code as the earlier assembly benchmark, verified against the compiled object files. Each run classifies the first 128 official MNIST test images using exact squared Euclidean 5-NN on the original 28×28 `uint8` pixels. The three training cases are 500 images in flash, the same 500 images copied to SRAM, and 4,000 images in flash. [Dataset indices and reference predictions](reference.json)

## Pico 2 results

Median wall-clock time for 128 test images over three runs. The speedup divides one-core time by two-core time.

| Training images | Storage | One core (s) | Two cores (s) | Two-core speedup | Accuracy, both |
|---:|---|---:|---:|---:|---:|
| 500 | Flash | 2.0391 | 2.9577 | 0.69× | 107/128 (83.59%) |
| 500 | SRAM | 0.6862 | 0.3729 | 1.84× | 107/128 (83.59%) |
| 4,000 | Flash | 10.9645 | 16.5171 | 0.66× | 114/128 (89.06%) |

Every one-core and two-core prediction matched the independent NumPy reference. The capture confirmed that each core performed 64 predictions in every two-core run.

Two cores helped when the training data was in SRAM. Both flash-backed cases took longer with two cores. The two workers share the Pico's flash interface, and these measurements include any contention on that path.

[Raw timings, executing core IDs, and predictions](results.json) · [USB serial log](serial.log)

### Individual batch timings

| Training images | Storage | Cores | Run 1 (s) | Run 2 (s) | Run 3 (s) |
|---:|---|---:|---:|---:|---:|
| 500 | Flash | 1 | 2.0389 | 2.0392 | 2.0391 |
| 500 | Flash | 2 | 2.9577 | 2.9588 | 2.9573 |
| 500 | SRAM | 1 | 0.6862 | 0.6862 | 0.6862 |
| 500 | SRAM | 2 | 0.3729 | 0.3729 | 0.3729 |
| 4,000 | Flash | 1 | 10.9645 | 10.9645 | 10.9652 |
| 4,000 | Flash | 2 | 16.5171 | 16.5186 | 16.5162 |

## Method

Both modes run from the same firmware at 150 MHz. In the one-core case, core 0 processes all 128 queries and core 1 waits on a semaphore. In the two-core case, each core processes 64 queries. Core 0 takes the even indices and core 1 the odd indices. The cores read the same training buffers and write distinct output entries, so the original test order is preserved.

Each core warms up on one image before the timed batch. The board times the whole batch, including signalling and waiting for the second core. Data copying and USB printing are outside the timed region. Three repetitions alternate the one-core and two-core order. The serial capture checks the executing core and prediction for every image.

## Build and run

Use Pico SDK 2.3.0 with TinyUSB, Arm GNU Toolchain 14.2.Rel1, CMake, and Python with NumPy and pyserial. Set `PICO_SDK_PATH` to the SDK checkout. The data generator expects the Keras MNIST archive with `x_train`, `y_train`, `x_test`, and `y_test`.

```sh
cmake -S . -B build -DPICO_BOARD=pico2 -DCMAKE_BUILD_TYPE=Release -DMNIST_NPZ=/path/to/mnist.npz
cmake --build build
```

Load [the multicore UF2](pico2_mnist_knn_multicore.uf2) in BOOTSEL mode. When the Pico exposes its USB serial port, run the capture script.

```sh
python3 capture_benchmark.py /dev/cu.usbmodemXXXX reference.json rerun
```
