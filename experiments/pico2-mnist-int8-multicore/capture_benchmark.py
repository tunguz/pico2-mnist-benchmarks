"""Run the benchmark over Pico USB CDC and check every result against NumPy."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median, quantiles
from time import monotonic, sleep

import serial

CASES = {
    "nn_core1": (60_000, 1),
    "nn_core2": (60_000, 2),
    "knn_core2_ram500": (500, 2),
}


def capture(port, log_path):
    clock = repeats = count = 0
    cases = {}
    network_logits = {}
    with serial.Serial(port, 115200, timeout=1) as usb, log_path.open("w") as log:
        sleep(0.35)
        usb.reset_input_buffer()
        usb.write(b"b")
        usb.flush()
        deadline = monotonic() + 600
        pending = bytearray()
        while monotonic() < deadline:
            pending.extend(usb.readline())
            if not pending.endswith(b"\n"):
                continue
            line = pending.decode("ascii").strip()
            pending.clear()
            print(line, file=log, flush=True)
            fields = line.split(",")
            match fields:
                case ["START", hz, runs, queries]:
                    if clock:
                        raise ValueError("Unexpected restart")
                    clock, repeats, count = map(int, (hz, runs, queries))
                    print(f"Pico clock {clock:,} Hz, {repeats} runs of {count} images per case", flush=True)
                case ["QUERY", name, run, index, core, prediction, elapsed]:
                    entry = cases.setdefault((name, int(run)), {"queries": []})
                    entry["queries"].append(tuple(map(int, (index, core, prediction, elapsed))))
                case ["CASE", name, run, training_rows, correct, elapsed]:
                    entry = cases[(name, int(run))]
                    entry.update(zip(("training_rows", "correct", "wall_us"), map(int, (training_rows, correct, elapsed))))
                    print(f"{name} run {run}: {int(elapsed) / 1e6:.4f} s, {correct}/{count} correct", flush=True)
                case ["LOGITS", index, core, *scores]:
                    index = int(index)
                    assert index not in network_logits and len(scores) == 10
                    assert int(core) == index % 2
                    network_logits[index] = list(map(int, scores))
                case ["DONE"]:
                    assert set(network_logits) == set(range(count))
                    return clock, repeats, count, cases, [network_logits[i] for i in range(count)]
                case ["ERROR", why]:
                    raise RuntimeError(why)
        raise TimeoutError("Pico benchmark did not report completion")


def summarize(clock, repeats, count, records, logits, knn_reference, nn_reference):
    expected = knn_reference
    assert nn_reference["test_indices"] == knn_reference["test_indices"]
    assert nn_reference["test_labels"] == knn_reference["test_labels"]
    assert logits == nn_reference["logits"]
    assert clock > 0 and repeats == 7 and count == len(expected["test_labels"])
    assert set(records) == {(name, repeat) for name in CASES for repeat in range(1, repeats + 1)}
    summary = {"clock_hz": clock, "test_images": count, "repeats": repeats, "cases": {},
               "network_logits": logits, "matched_network_logits": count * 10}
    for name, (rows, cores) in CASES.items():
        result = []
        baseline = (nn_reference["predictions"] if name.startswith("nn_")
                    else knn_reference["predictions"][str(rows)])
        correct = sum(label == prediction for label, prediction in zip(expected["test_labels"], baseline))
        for repeat in range(1, repeats + 1):
            entry = records[(name, repeat)]
            indices, owners, labels, elapsed = map(list, zip(*entry["queries"]))
            assert indices == list(range(count)) and labels == baseline
            assert owners == [i % cores for i in indices]
            core_times = [sum(elapsed[i::cores]) for i in range(cores)]
            assert min(elapsed) > 0 and max(core_times) <= entry["wall_us"]
            assert entry["correct"] == correct and rows == entry["training_rows"]
            result.append({
                "wall_us": entry["wall_us"], "query_us": elapsed, "query_cores": owners,
                "per_core_query_us": core_times, "predictions": labels,
            })
        times = [t for run in result for t in run["query_us"]]
        summary["cases"][name] = {
            "training_rows": rows,
            "active_cores": cores,
            "correct": correct,
            "matches_numpy_per_run": count,
            "median_batch_seconds": median(run["wall_us"] for run in result) / 1e6,
            "median_query_ms": median(times) / 1000,
            "p95_query_ms": quantiles(times, n=100, method="inclusive")[94] / 1000,
            "runs": result,
        }
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("port")
    parser.add_argument("knn_reference", type=Path)
    parser.add_argument("network_reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    knn_reference = json.loads(args.knn_reference.read_text())
    nn_reference = json.loads(args.network_reference.read_text())
    assert nn_reference["archive_sha256"] == knn_reference["archive_sha256"]
    data = capture(args.port, args.output / "serial.log")
    summary = summarize(*data, knn_reference, nn_reference)
    (args.output / "results.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
