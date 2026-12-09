# Full MNIST int8 inference on three Raspberry Pi boards

The Pi 5, Pi Zero 2 W, and Pico 2 use the same fixed-point forward pass and exported weights from the 60,000-image training run. The Pico 2 uses Thumb-2 DSP instructions. The Linux Pi 5 uses NEON signed dot products and the Pi Zero 2 W uses NEON widening multiplication. [Training and model source](../pico2-mnist-int8-network/README.md)

## Results

Median inference time over three full passes with the same exported int8 model and the same 10,000 test images. Times sum the 79 timed batches per pass. The values in parentheses show speedup over one core on the same board. File loading, USB transfers to the Pico 2, and verification are outside the timer.

| Board | Training images | One core (s) | Two cores (s) | Three cores (s) | Four cores (s) | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Pi 5 | 60,000 | 0.0450 | 0.0234 (1.92×) | 0.0161 (2.80×) | 0.0126 (3.58×) | 9,757/10,000 (97.57%) |
| Pi Zero 2 W | 60,000 | 0.5641 | 0.2865 (1.97×) | 0.1919 (2.94×) | 0.1683 (3.35×) | 9,757/10,000 (97.57%) |
| Pico 2 | 60,000 | 33.0913 | 17.5731 (1.88×) | — | — | 9,757/10,000 (97.57%) |

All three boards produced identical labels and integer class scores for every test image at every measured core count.

Pi 5 [1–2 cores](results/pi5.json) and [3–4 cores](results/pi5-cores-3-4.json) · Pi Zero 2 W [1–2 cores](results/pi-zero2-w.json) and [3–4 cores](results/pi-zero2-w-cores-3-4.json) · [Pico 2 results](results/pico2.json)

## Method

Each timed pass predicts the 10,000 official test images in batches of 128, with 16 images in the last batch. Each board runs three full passes per core count. Each worker handles every Nth image within a batch, where N is the core count. Linux uses the first N CPUs in the pinning order 2, 3, 1, 0. The Pico 2 runs at 150 MHz.

The two selected core configurations alternate order across batches. Each pass warms up both configurations using the first batch. The Linux harness first runs 128 additional untimed batches per configuration to wake the CPU frequency governor. The batch timer includes input conversion, class-score computation, label selection, and worker dispatch and synchronization. The total for a full pass is the sum of the timed batches. File loading, Pico USB transfers, checksums, and output are outside that timer.

The host computes a full integer reference from the exported weights. The capture tool checks the CRC of each batch of input bytes, all 10,000 labels, and all 100,000 integer class scores in each pass. The results keep per-batch nanoseconds, the verified labels, and a checksum of the complete class-score stream.

## Reproduce

Use the checksum-verified Keras MNIST archive. From the repository root, prepare the inputs and reference with Python and NumPy.

```sh
python3 experiments/full-mnist-int8/capture.py prepare /path/to/keras-mnist.npz /path/to/assets
```

On the Pi 5 or Pi Zero 2 W, build the Linux harness with GCC. For extracted Pi 5 libc headers, see the [Linux build instructions](../pi-linux-int8/README.md). A writable RAM directory can hold the binary and input file.

```sh
experiments/pi-linux-int8/build.sh /path/to/full-benchmark experiments/full-mnist-int8/linux_benchmark.c
/path/to/full-benchmark /path/to/assets/images.u8 > /path/to/board.capture
python3 experiments/full-mnist-int8/capture.py linux /path/to/board.capture /path/to/assets /path/to/board.json
```

The Linux harness defaults to one and two cores. To select three and four cores, pass both counts in ascending order.

```sh
/path/to/full-benchmark /path/to/assets/images.u8 3 4 > /path/to/board-cores-3-4.capture
python3 experiments/full-mnist-int8/capture.py linux /path/to/board-cores-3-4.capture /path/to/assets /path/to/board-cores-3-4.json
```

On the Pico 2, flash the [full-test UF2](pico2_full_mnist_int8.uf2) in BOOTSEL mode. Use Python with pyserial on the host to send the same inputs and check the device's replies.

```sh
python3 experiments/full-mnist-int8/capture.py pico /dev/cu.usbmodemXXXX /path/to/assets /path/to/pico2.json
```

To rebuild the Pico firmware, use Pico SDK 2.3.0 with TinyUSB and Arm GNU Toolchain 14.2.Rel1.

```sh
cmake -S experiments/full-mnist-int8 -B build/full-mnist-int8 -DPICO_BOARD=pico2 -DCMAKE_BUILD_TYPE=Release
cmake --build build/full-mnist-int8
```
