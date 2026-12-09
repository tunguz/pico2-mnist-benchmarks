# MNIST uint8 5-NN on Raspberry Pi Pico 2

The firmware uses the portable squared-Euclidean 5-NN implementation from the Raspberry Pi 5 repository at the commit in [reference-commit.txt](reference-commit.txt). It runs on one Cortex-M33 core. All images retain their original 28×28, 8-bit pixels.

The 4,000-image training set has 400 images per digit. Its first 500 rows have 50 images per digit and are used for the flash-versus-SRAM comparison. One corpus is embedded in flash and the 500-image subset is also copied into SRAM. All three cases predict the first 128 official test images. [Selection and independent NumPy predictions](reference.json)

## Pico 2 results

Measured December 9, 2026 on one Cortex-M33 core at 150 MHz. The batch time is the median of three 128-image runs. The per-image median and p95 pool all three runs.

| Training images | Training storage | 128 images (s) | Median per image (ms) | p95 per image (ms) | Accuracy |
|---:|---|---:|---:|---:|---:|
| 500 | Flash | 6.1324 | 47.91 | 47.94 | 107/128 (83.59%) |
| 500 | SRAM | 2.3471 | 18.34 | 18.34 | 107/128 (83.59%) |
| 4,000 | Flash | 48.9868 | 382.71 | 382.79 | 114/128 (89.06%) |

All 1,152 timed predictions matched the NumPy reference. Moving the same 500 training images from flash to SRAM gave a 2.61× speedup.

[Raw timings and predictions](results.json) · [USB serial log](serial.log)

## Timing

The Pico reads its hardware microsecond timer around each prediction. Each of the three cases has one warm-up prediction followed by 128 timed predictions, repeated three times. All queries are copied into SRAM before timing. Dataset copies and USB output are outside the timed region. The capture script checks each predicted label, the device-reported accuracy and every run total against the per-image records.

## Build and run

Use the Pico SDK with the TinyUSB submodule initialized, Arm GNU Toolchain, CMake, and Python with NumPy and pyserial. The measured build uses Pico SDK 2.3.0 and GCC 14.2.1 at `-O3`. Set `PICO_SDK_PATH` to the SDK checkout and use the Keras MNIST NPZ containing `x_train`, `y_train`, `x_test`, and `y_test`.

```sh
cmake -S . -B build -DPICO_BOARD=pico2 -DCMAKE_BUILD_TYPE=Release -DMNIST_NPZ=/path/to/mnist.npz
cmake --build build
```

After backing up the board, load [the UF2](pico2_mnist_knn.uf2) in BOOTSEL mode. Once the firmware enumerates as USB serial, capture a run with the detected serial port.

```sh
python3 capture_benchmark.py /dev/cu.usbmodemXXXX reference.json rerun
```
