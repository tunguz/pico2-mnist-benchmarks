"""Build deterministic MNIST subsets and an independent integer 5-NN reference."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import numpy as np

PIXELS = 28 * 28
FLASH_ROWS = 4_000
RAM_ROWS = 500
TEST_ROWS = 128
SEED = 20261209


def select_rows(labels):
    rng = np.random.default_rng(SEED)
    small, remaining = [], []
    for digit in range(10):
        rows = rng.permutation(np.flatnonzero(labels == digit))
        small.extend(rows[:RAM_ROWS // 10])
        remaining.extend(rows[RAM_ROWS // 10:FLASH_ROWS // 10])
    return np.array(sorted(small) + sorted(remaining))


def predict(train, labels, queries):
    train = train.astype(np.int32)
    predictions = []
    for query in queries:
        differences = train - query
        distances = np.einsum("ij,ij->i", differences, differences)
        neighbors = np.argsort(distances, kind="stable")[:5]
        votes = np.bincount(labels[neighbors], minlength=10)
        predictions.append(int(np.argmax(votes)))
    return predictions


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with np.load(args.archive, allow_pickle=False) as mnist:
        x_train = mnist["x_train"].reshape(60_000, PIXELS)
        y_train = mnist["y_train"]
        x_test = mnist["x_test"].reshape(10_000, PIXELS)[:TEST_ROWS]
        y_test = mnist["y_test"][:TEST_ROWS]
    assert all(array.dtype == np.uint8 for array in (x_train, y_train, x_test, y_test))
    selected = select_rows(y_train)
    assert len(np.unique(selected)) == FLASH_ROWS
    train, train_labels = x_train[selected], y_train[selected]
    assert np.all(np.bincount(train_labels, minlength=10) == FLASH_ROWS // 10)
    assert np.all(np.bincount(train_labels[:RAM_ROWS], minlength=10) == RAM_ROWS // 10)
    arrays = {"train": train, "train_labels": train_labels, "test": x_test, "test_labels": y_test}

    assembly = ['.section .rodata.mnist, "a", %progbits']
    header = ["#pragma once", "", "#include <stdint.h>", "",
              f"#define MNIST_PIXELS {PIXELS}", f"#define MNIST_FLASH_ROWS {FLASH_ROWS}",
              f"#define MNIST_RAM_ROWS {RAM_ROWS}", f"#define MNIST_TEST_ROWS {TEST_ROWS}", ""]
    for name, array in arrays.items():
        file = out / f"{name}.bin"
        file.write_bytes(array.tobytes())
        symbol = f"mnist_{name}"
        assembly.extend([".balign 4", f".global {symbol}", f"{symbol}:", f".incbin {json.dumps(str(file))}"])
        header.append(f"extern const uint8_t {symbol}[{array.size}];")
    (out / "mnist_data.S").write_text("\n".join(assembly) + "\n")
    (out / "mnist_data.h").write_text("\n".join(header) + "\n")

    with args.archive.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    result = {
        "archive_sha256": digest,
        "pixels": PIXELS,
        "seed": SEED,
        "train_indices": selected.tolist(),
        "test_indices": list(range(TEST_ROWS)),
        "test_labels": y_test.tolist(),
        "predictions": {
            str(count): predict(train[:count], train_labels[:count], x_test)
            for count in (RAM_ROWS, FLASH_ROWS)
        },
    }
    (out / "reference.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
