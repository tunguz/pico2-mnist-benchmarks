# Data and firmware notices

## MNIST

The UF2 files contain selected images and labels from the MNIST handwritten digit database. The selection and layout change, while the 28×28 pixel values are preserved. MNIST is copyright Yann LeCun and Corinna Cortes and derives from NIST datasets. The MNIST material in this repository and in the UF2 files is shared under CC BY-SA 3.0. [MNIST dataset and attribution](https://keras.io/api/datasets/mnist/) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)

## Firmware dependencies

The benchmark firmware links the Raspberry Pi Pico SDK 2.3.0, its TinyUSB submodule, the SDK printf implementation, and Arm GNU Toolchain 14.2.Rel1 runtimes.

| Component | License notice | Source |
|---|---|---|
| Pico SDK | [BSD 3-Clause](pico-sdk.txt) | [Pico SDK 2.3.0](https://github.com/raspberrypi/pico-sdk/tree/2.3.0) |
| TinyUSB | [MIT](tinyusb.txt) | [TinyUSB 86ad6e5](https://github.com/hathach/tinyusb/tree/86ad6e56c1700e85f1c5678607a762cfe3aa2f47) |
| Pico printf | [MIT](pico-printf.txt) | [Pico SDK printf](https://github.com/raspberrypi/pico-sdk/tree/2.3.0/src/rp2_common/pico_printf) |
| Newlib | [Newlib notices](newlib.txt) | [Newlib 7923059](https://github.com/cygwin/cygwin/tree/7923059bff6c120c6fb74b63c7553ea345c0a8f3) |
| GCC runtime | [GPLv3](gpl-3.0.txt) with the [GCC Runtime Library Exception](gcc-runtime-exception.txt) | [Arm GNU Toolchain source releases](https://developer.arm.com/downloads/-/arm-gnu-toolchain-downloads) |

The benchmark C reference originated in the [Pi 5 MNIST kNN project](https://github.com/tunguz/pi-5-mnist-knn). Each project directory records the original source commit in `reference-commit.txt`.
