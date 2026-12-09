# The Pico 2 int8 model on Pi 5 and Pi Zero 2 W

The Linux benchmark builds the Pico 2’s integer forward pass and exported weights directly from the original network project. The Pi 5 uses NEON signed dot products, and the Pi Zero 2 W uses NEON widening multiplies. Only the dot-product kernel differs. Both boards ran the first 128 official MNIST test images using the model trained on all 60,000 training images. [Shared model source](../pico2-mnist-int8-network) · [Pico 2 reference results](../pico2-mnist-int8-multicore/results.json)

## Timing and verification

The single-core run is pinned to CPU 2. With two cores, CPU 2 handles even indices and CPU 3 handles odd indices. Each configuration has 128 untimed warm-up batches and 21 timed batches. The reported median measures batch wall time, including worker dispatch and synchronization for the two-core runs. Loading inputs and producing verification output are outside the timed region. The verifier compares all 128 labels and all 1,280 class scores in each configuration with the Pico 2 output. [Pi 5 raw timings and scores](results/pi5.json) · [Pi Zero 2 W raw timings and scores](results/pi-zero2-w.json)

## Reproduce

Run the build script on an AArch64 Pi 5 or an ARMv7 Pi Zero 2 W with GCC and POSIX threads. To use locally extracted `libc6-dev` files on a Pi 5, set `KNN5_LIBC_HEADERS` to their sysroot. If building on a full root filesystem, choose a writable build directory and set `TMPDIR` there.

From the repository root, extract the first 128 uncompressed test images from the same Keras MNIST archive with Python and NumPy.

```sh
python3 - /path/to/keras-mnist.npz <<'PY'
import hashlib
from pathlib import Path
import sys
import numpy as np

with np.load(sys.argv[1], allow_pickle=False) as mnist:
    pixels = mnist["x_test"][:128].tobytes()
assert hashlib.sha256(pixels).hexdigest() == "d1649842ffaa12157f120bbd13fbdda56327b66a1bc5c793a767de5605ae62b0"
Path("queries.u8").write_bytes(pixels)
PY

experiments/pi-linux-int8/build.sh ./benchmark
./benchmark queries.u8 > linux-int8.csv
python3 experiments/pi-linux-int8/verify_results.py linux-int8.csv linux-int8.json
```
