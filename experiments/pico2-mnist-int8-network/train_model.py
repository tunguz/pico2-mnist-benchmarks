"""Train a tiny MNIST MLP and export the Pico's exact int8 model and reference outputs."""
from argparse import ArgumentParser
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

PIXELS = 784
HIDDEN = 64
DIGITS = 10
EPOCHS = 20
BATCH = 256
SEED = 20261209
INPUT_EXPONENT = -7
PICO_TEST_IMAGES = 128


def scale_exponent(values):
    peak = float(np.max(np.abs(values)))
    return int(np.ceil(np.log2(peak / 127)))


def quantize_weights(weights):
    exponent = scale_exponent(weights)
    quantized = np.rint(weights / (2.0**exponent))
    assert np.max(np.abs(quantized)) <= 127
    return quantized.astype(np.int8), exponent


def predict_integer(inputs, weight1, bias1, weight2, bias2, shift):
    pixels = (inputs >> 1).astype(np.int32)
    hidden_acc = pixels @ weight1.astype(np.int32).T + bias1
    hidden = np.clip((np.maximum(hidden_acc, 0) + (1 << (shift - 1))) >> shift, 0, 127)
    return hidden @ weight2.astype(np.int32).T + bias2


def write_model(path, parameters, shift):
    header = [
        "#pragma once", "", "#include <stdint.h>", "",
        f"#define NN_INPUTS {PIXELS}", f"#define NN_HIDDEN {HIDDEN}",
        f"#define NN_OUTPUTS {DIGITS}", f"#define NN_HIDDEN_SHIFT {shift}", "",
        "// Integer operands are 4-byte aligned for the Cortex-M33 dot product.",
    ]
    for name, values in parameters.items():
        c_type = {np.dtype("int8"): "int8_t", np.dtype("int32"): "int32_t"}[values.dtype]
        flat = values.reshape(-1)
        header.append(f"_Alignas(4) static const {c_type} {name}[{len(flat)}] = {{")
        for offset in range(0, len(flat), 28):
            header.append("    " + ", ".join(str(value) for value in flat[offset:offset + 28]) + ",")
        header.extend(["};", ""])
    path.write_text("\n".join(header))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    torch.manual_seed(SEED)
    with np.load(args.archive, allow_pickle=False) as archive:
        train_pixels = archive["x_train"].reshape(60_000, PIXELS)
        train_labels = archive["y_train"]
        test_pixels = archive["x_test"].reshape(10_000, PIXELS)
        test_labels = archive["y_test"]
    assert all(values.dtype == np.uint8 for values in (train_pixels, train_labels, test_pixels, test_labels))

    x_train = torch.from_numpy(train_pixels >> 1).float().mul_(2.0**INPUT_EXPONENT)
    y_train = torch.from_numpy(train_labels).long()
    x_test = torch.from_numpy(test_pixels >> 1).float().mul_(2.0**INPUT_EXPONENT)
    model = nn.Sequential(nn.Linear(PIXELS, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, DIGITS))
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.0003)
    criterion = nn.CrossEntropyLoss()
    epoch_stats = []
    print(f"PyTorch {torch.__version__}, Mac CPU, {len(x_train):,} training images", flush=True)
    for epoch in range(EPOCHS):
        if epoch in (11, 16):
            opt.param_groups[0]["lr"] *= 0.5
        lr = opt.param_groups[0]["lr"]
        correct, sum_loss = 0, 0.0
        for indices in torch.randperm(len(x_train)).split(BATCH):
            opt.zero_grad(set_to_none=True)
            output = model(x_train[indices])
            loss = criterion(output, y_train[indices])
            loss.backward()
            opt.step()
            correct += int((output.argmax(1) == y_train[indices]).sum())
            sum_loss += loss.item() * len(indices)
        row = {"epoch": epoch + 1, "learning_rate": lr,
               "mean_training_loss": sum_loss / len(x_train), "training_correct": correct}
        epoch_stats.append(row)
        print(f"Epoch {epoch + 1:02}  loss {row['mean_training_loss']:.5f}  correct {correct}/60000", flush=True)

    with torch.no_grad():
        hidden = model[:2](x_train).numpy()
        float_predictions = model(x_test).argmax(1).numpy()
        weight1, exponent1 = quantize_weights(model[0].weight.numpy())
        weight2, exponent2 = quantize_weights(model[2].weight.numpy())
        hidden_exponent = scale_exponent(hidden)
        bias1 = np.rint(model[0].bias.numpy() / 2.0**(exponent1 + INPUT_EXPONENT)).astype(np.int32)
        bias2 = np.rint(model[2].bias.numpy() / 2.0**(exponent2 + hidden_exponent)).astype(np.int32)
    shift = hidden_exponent - INPUT_EXPONENT - exponent1
    assert 1 <= shift <= 30
    assert PIXELS * 127**2 + np.max(np.abs(bias1)) + (1 << (shift - 1)) < 2**31
    assert HIDDEN * 127**2 + np.max(np.abs(bias2)) < 2**31
    logits = predict_integer(test_pixels, weight1, bias1, weight2, bias2, shift)
    predictions = logits.argmax(1)
    parameters = {"nn_weight1": weight1, "nn_bias1": bias1, "nn_weight2": weight2, "nn_bias2": bias2}
    write_model(args.output / "nn_model.h", parameters, shift)

    with args.archive.open("rb") as file:
        archive_hash = file_digest(file, "sha256").hexdigest()
    result = {
        "archive_sha256": archive_hash, "training_images": len(x_train),
        "architecture": [PIXELS, HIDDEN, DIGITS], "payload_bytes": sum(a.nbytes for a in parameters.values()),
        "seed": SEED, "epochs": epoch_stats, "train_batch_size": BATCH, "pytorch": torch.__version__,
        "quantization": {"input_exponent": INPUT_EXPONENT, "weight1_exponent": exponent1,
                         "hidden_exponent": hidden_exponent, "weight2_exponent": exponent2, "hidden_shift": shift},
        "host_full_test": {"images": len(test_labels),
                           "float_correct": int(np.count_nonzero(float_predictions == test_labels)),
                           "int8_correct": int(np.count_nonzero(predictions == test_labels))},
        "test_indices": list(range(PICO_TEST_IMAGES)),
        "test_labels": test_labels[:PICO_TEST_IMAGES].tolist(),
        "predictions": predictions[:PICO_TEST_IMAGES].tolist(),
        "logits": logits[:PICO_TEST_IMAGES].tolist(),
    }
    (args.output / "nn_reference.json").write_text(json.dumps(result, indent=2) + "\n")
    count = int(np.count_nonzero(predictions[:PICO_TEST_IMAGES] == test_labels[:PICO_TEST_IMAGES]))
    print(f"Host int8: {count}/128 Pico subset, {result['host_full_test']['int8_correct']}/10000 full test; "
          f"{result['payload_bytes']} model bytes", flush=True)


if __name__ == "__main__":
    main()
