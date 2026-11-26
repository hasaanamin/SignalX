"""Measure single-frame and contiguous-IQ decisions on independent RF captures."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.evaluate_ota_modulation import capture_cases, capture_partition
from signal_processing.classification.ota_features import COHERENT_SAMPLES, MAX_FRAMES


def sjsu_cases(data):
    for label in ("bpsk", "qpsk", "16qam", "64qam"):
        path = data / "sjsu" / f"{label}.npy"
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        iq = np.load(path, mmap_mode="r", allow_pickle=False)
        yield dict(source="SJSU", group=label, capture=path.stem, expected=label,
                   start=COHERENT_SAMPLES, stop=len(iq) - COHERENT_SAMPLES, iq=iq,
                   measured_full_band_snr_db=None, sha256=digest)


def evaluate_capture(estimator, case, windows):
    iq, start, stop = (case[key] for key in ("iq", "start", "stop"))
    available = (stop - start) // COHERENT_SAMPLES
    offsets = start + COHERENT_SAMPLES * np.linspace(0, available - 1, min(available, windows), dtype=int)
    if not len(offsets):
        raise ValueError(f"Capture has no complete observation: {case['capture']}")
    outcomes = {"128": Counter(), str(128 * MAX_FRAMES): Counter(), str(COHERENT_SAMPLES): Counter()}
    for offset in offsets:
        frame = iq[offset:offset + COHERENT_SAMPLES].reshape(-1, 128)
        scores = estimator.predict_iq_proba(frame)
        outcomes["128"].update(estimator.classes_[scores.argmax(1)].tolist())
        for key, frames in ((str(128 * MAX_FRAMES), MAX_FRAMES), (str(COHERENT_SAMPLES), len(frame))):
            predicted = estimator.classes_[scores[:frames].mean(0).argmax()]
            outcomes[key][predicted] += 1
    return {key: {"decisions": sum(counts.values()), "correct": counts.get(case["expected"], 0),
                  "predictions": counts} for key, counts in outcomes.items()}


def main():
    import torch

    from benchmarks.train_ota_short_neural import CLASSES
    from signal_processing.classification.ota_neural import TorchIQScores

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--network", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--windows", type=int, default=12)
    parser.add_argument("--held-out", action="store_true",
                        help="Use only recording groups reserved for cross-receiver testing")
    args = parser.parse_args()
    if args.windows < 1:
        parser.error("Use at least one window per capture")
    torch.set_num_threads(2)
    network = args.network.read_bytes()
    estimator = TorchIQScores(network, [label.lower() for label in CLASSES])
    cases = [*capture_cases(args.data, args.prior), *sjsu_cases(args.data)]
    report = []
    for case in cases:
        if args.held_out and capture_partition(case) != "test":
            continue
        result = evaluate_capture(estimator, case, args.windows)
        report.append({**{key: value for key, value in case.items() if key != "iq"}, "top1": result})
        spectrum = result[str(COHERENT_SAMPLES)]
        print(case["capture"], case["expected"], case["measured_full_band_snr_db"],
              dict(spectrum["predictions"]), flush=True)
    args.output.write_text(json.dumps({"model_sha256": hashlib.sha256(network).hexdigest(),
                                      "captures": report}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
