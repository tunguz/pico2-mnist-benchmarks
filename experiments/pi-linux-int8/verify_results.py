"""Verify the Linux benchmark against the Pico 2 and save every timed batch."""
from argparse import ArgumentParser
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

EXPERIMENTS = Path(__file__).resolve().parents[1]
MODEL = EXPERIMENTS / "pico2-mnist-int8-network/model"
PICO = EXPERIMENTS / "pico2-mnist-int8-multicore/results.json"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    reference = json.loads((MODEL / "nn_reference.json").read_text())
    pico = json.loads(PICO.read_text())
    expected = reference["predictions"]
    assert pico["network_logits"] == reference["logits"]
    assert all(run["predictions"] == expected for run in pico["cases"]["nn_core2"]["runs"])
    assert len(expected) == 128

    environment = {}
    timings = {1: [], 2: []}
    outputs = {1: [], 2: []}
    settings = None
    kernel = None
    with args.log.open(newline="") as stream:
        for kind, *fields in csv.reader(stream):
            if kind == "ENV":
                key, value = fields
                assert key not in environment
                environment[key] = value
            elif kind == "SETTINGS":
                count, warmups, cpu0, cpu1 = map(int, fields)
                settings = {"test_images": count, "warmups": warmups, "cpu_order": [cpu0, cpu1]}
            elif kind == "KERNEL":
                kernel, = fields
            elif kind == "TIMING":
                cores, index, nanoseconds = map(int, fields)
                assert nanoseconds > 0 and index == len(timings[cores])
                timings[cores].append(nanoseconds)
            elif kind == "OUTPUT":
                cores, index, label, *scores = map(int, fields)
                assert index == len(outputs[cores]) and len(scores) == 10
                outputs[cores].append((label, scores))
            else:
                raise ValueError(f"Unknown benchmark record: {kind}")

    assert settings == {"test_images": 128, "warmups": 128, "cpu_order": [2, 3]}
    assert kernel in {"NEON SDOT", "NEON widening multiply",
                      "NEON four-neuron SDOT", "NEON four-neuron widening multiply"}
    if "model_header_sha256" in environment:
        assert environment["model_header_sha256"] == hashlib.sha256((MODEL / "nn_model.h").read_bytes()).hexdigest()
    if "test_pixels_sha256" in environment:
        assert environment["test_pixels_sha256"] == "d1649842ffaa12157f120bbd13fbdda56327b66a1bc5c793a767de5605ae62b0"
    expected_correct = sum(actual == truth for actual, truth in zip(expected, reference["test_labels"]))
    result = {**settings, "training_images": reference["training_images"], "repeats": 21,
              "kernel": kernel, "environment": environment, "cases": {}}
    for cores in (1, 2):
        labels, scores = map(list, zip(*outputs[cores]))
        assert labels == expected and scores == pico["network_logits"]
        assert len(timings[cores]) == 21
        result["cases"][str(cores)] = {
            "active_cores": cores, "correct": expected_correct, "labels_matching_pico": len(labels),
            "class_scores_matching_pico": sum(map(len, scores)),
            "median_batch_seconds": median(timings[cores]) / 1e9,
            "batch_ns": timings[cores], "predictions": labels, "logits": scores,
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for cores, values in result["cases"].items():
        print(f"{cores} core(s): {values['median_batch_seconds'] * 1000:.4f} ms, "
              f"{expected_correct}/128 correct, all labels and integer scores match the Pico 2")


if __name__ == "__main__":
    main()
