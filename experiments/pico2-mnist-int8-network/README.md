# Quantized MNIST network on Raspberry Pi Pico 2

The Mac trained a 784 → 64 → 10 dense network with a ReLU hidden layer on all 60,000 official MNIST training images. Training used 20 fixed epochs of AdamW with no test-set feedback. The exporter rounded the weights to signed 8-bit integers, calibrated the hidden activation scale on the training data, and stored biases as 32-bit integers. The model has a 51,112-byte parameter payload in flash. [Training log](training.log) · [Model and host reference](model/nn_reference.json)

The Pico uses integer-only inference. The inner dot product uses the Cortex-M33 Thumb-2 DSP instructions `SXTB16` and `SMLAD`. The benchmark checks every predicted label and all 1,280 integer class scores against an independent NumPy implementation.

## Pico 2 results

Median wall-clock time for 128 images and pooled per-image median over three runs.

| Model | Training images | Storage | 128 images (s) | Median per image (ms) | Accuracy |
|---|---:|---|---:|---:|---:|
| Quantized network | 60,000 | Flash | 0.4231 | 3.303 | 127/128 (99.22%) |
| Thumb-2 kNN | 500 | Flash | 2.0328 | 16.023 | 107/128 (83.59%) |
| Thumb-2 kNN | 500 | SRAM | 0.6862 | 5.416 | 107/128 (83.59%) |
| Thumb-2 kNN | 4,000 | Flash | 10.9599 | 81.642 | 114/128 (89.06%) |

All 1,536 timed predictions agreed with their host references. All 1,280 integer network class scores matched exactly.

The earlier two-core SRAM kNN run took 0.3729 s on the same 128 images and scored 107/128. The table above uses one core for all methods.

[Raw device timings, predictions, and scores](results.json) · [USB serial log](serial.log)

## Method

The network and exact Thumb-2 5-NN ran in the same firmware on one 150 MHz Cortex-M33 core. They used the first 128 official test images, with identical 28×28 source pixels. The three kNN training sets use the same selected images as the earlier kNN benchmark. The network includes input quantization in its timed region. [kNN sample indices and reference predictions](knn_reference.json)

The reported batch times are medians of three runs. Each run warms up one prediction and uses the Pico's hardware timer for wall-clock batch and per-image times. Data loading, serial transfers, and the extra class-score verification pass are outside the measured region. The image count in the network row describes its training set. The board stores the parameters and the benchmark data used by the kNN paths.

## Reproduce

Use the original Keras MNIST NPZ with `x_train`, `y_train`, `x_test`, and `y_test`. Use Python with PyTorch and NumPy for training and with pyserial for USB capture. The included `model/nn_model.h` reproduces the measured build. To train again on the Mac, run:

```sh
python3 train_model.py /path/to/mnist.npz model
```

Set `PICO_SDK_PATH` to a Pico SDK 2.3.0 checkout with TinyUSB and add Arm GNU Toolchain 14.2.Rel1 to your path.

```sh
cmake -S . -B build -DPICO_BOARD=pico2 -DCMAKE_BUILD_TYPE=Release -DMNIST_NPZ=/path/to/mnist.npz
cmake --build build
```

Load the [benchmark firmware](pico2_mnist_int8_network.uf2) in BOOTSEL mode. Once the Pico exposes USB serial, start the benchmark.

```sh
python3 capture_benchmark.py /dev/cu.usbmodemXXXX knn_reference.json model/nn_reference.json rerun
```
