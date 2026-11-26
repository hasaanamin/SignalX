"""Calibrate long-window PSK harmonic evidence on measured capture groups."""

import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.evaluate_ota_modulation import capture_cases, capture_partition
from benchmarks.replay_ota_scale import sjsu_cases
from benchmarks.train_ota_capture_verifier import migou_cases
from signal_processing.classification.ota_features import (
    COHERENT_SAMPLES,
    coherent_features,
    match_psk_harmonics,
    psk_harmonics,
    psk_symbol_harmonics,
    symbol_clock_strength,
)


def windows_for(case):
    start, stop = case["start"], case["stop"]
    windows = (stop - start) // COHERENT_SAMPLES
    steps = start + COHERENT_SAMPLES * np.linspace(0, windows - 1, min(28, windows), dtype=int)
    return np.stack([case["iq"][offset:offset + COHERENT_SAMPLES] for offset in steps])


def measure(case):
    iq = windows_for(case)
    return coherent_features(iq), symbol_clock_strength(iq)


def calibrate(partitions):
    gates = {}
    for label in ("bpsk", "8psk"):
        inputs = [(expected == label, *psk_harmonics(rows, label), clocks) for expected, rows, clocks in partitions]
        true = [row for truth, *row in inputs if truth]
        if not true:
            continue
        negative = [row for truth, *row in inputs if not truth]
        peaks, ratios, clocks = [np.concatenate(column) for column in zip(*true)]
        minimum_ratio = .93 if label == "bpsk" else 1.05
        peak_grid = np.unique(np.r_[.045, np.quantile(peaks.max(1), np.linspace(0, 1, 18))])
        ratio_grid = np.unique(np.r_[minimum_ratio, np.quantile(ratios.max(1), np.linspace(0, 1, 18))])
        clock_grid = np.unique(np.r_[.025, np.quantile(clocks, np.linspace(0, 1, 12))])
        best = (0, 0.)
        for peak, ratio, clock in product(peak_grid[peak_grid >= .045], ratio_grid[ratio_grid >= minimum_ratio],
                                          clock_grid[clock_grid >= .025]):
            wins = int((((peaks >= peak) & (ratios >= ratio)).any(1) & (clocks >= clock)).sum())
            if wins < 5 or wins < best[0]:
                continue
            losses = [(((p >= peak) & (r >= ratio)).any(1) & (c >= clock)).mean() for p, r, c in negative]
            if any(rate > .035 for rate in losses):
                continue
            score = (wins, -sum(losses))
            if score > best:
                best = score
                gates[label] = dict(strength=float(peak), ratio=float(ratio), clock=float(clock))
    return gates


def fit_symbol_gate(cases):
    measured = [(case, np.array([psk_symbol_harmonics(iq) for iq in windows_for(case)])) for case in cases]
    calibration = [(case, rows) for case, rows in measured if capture_partition(case) == "train"]
    positive = np.concatenate([rows for case, rows in calibration if case["expected"] == "8psk"])
    negative = np.concatenate([rows for case, rows in calibration if case["expected"] != "8psk"])
    gate = None
    best = (0, -np.inf)
    for cutoff in product((.08, .10, .12), (.23, .30, .40, .50), (1.5, 2., 3.)):
        if (negative >= cutoff).all(1).any():
            continue
        fit = int((positive >= cutoff).all(1).sum()), sum(cutoff)
        if fit > best and fit[0] >= 5:
            gate, best = cutoff, fit
    if gate is None:
        raise ValueError("The measured controls did not support an 8PSK gate")
    report = []
    for case, rows in measured:
        split = capture_partition(case)
        report.append(dict(name=case["capture"], expected=case["expected"], split=split,
                           eight_psk=int((rows >= gate).all(1).sum()), windows=len(rows)))
        print(report[-1], flush=True)
    return dict(clock=gate[0], strength=gate[1], ratio=gate[2]), report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "prior", "migou", "base", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--symbol-8psk", action="store_true",
                        help="Fit the 8PSK gate after blind symbol timing recovery using calibration recordings")
    parser.add_argument("--short-model", type=Path,
                        help="Use this checkpoint for short observations and retain --base for long recordings")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = [*capture_cases(args.data, args.prior), *sjsu_cases(args.data), *migou_cases(args.migou)]
    if args.symbol_8psk:
        with threadpool_limits(1):
            gate, report = fit_symbol_gate(data)
        (args.output / "metrics.json").write_text(json.dumps(dict(gate=gate, captures=report), indent=2),
                                                  encoding="utf-8")
        model = joblib.load(args.base)
        model["psk_symbol_gate"] = gate
        if args.short_model:
            short = joblib.load(args.short_model)
            if (short["profile"], short["sklearn_version"]) != (model["profile"], model["sklearn_version"]):
                raise ValueError("Incompatible short-observation checkpoint")
            model["recording_models"] = model["models"]
            model["models"] = short["models"]
        joblib.dump(model, args.output / "model.joblib", compress=3)
        return
    with threadpool_limits(1):
        measured = [(case, *measure(case)) for case in data if capture_partition(case) != "train"]
    gates = calibrate([(case["expected"], features, clocks) for case, features, clocks in measured
                       if capture_partition(case) == "validation"])
    report = []
    for case, features, clocks in measured:
        outputs = Counter(match_psk_harmonics(row[None, :], np.array([clock]), gates) or "declined"
                          for row, clock in zip(features, clocks))
        record = dict(name=case["capture"], expected=case["expected"], split=capture_partition(case), outputs=outputs)
        report.append(record)
        print(record, flush=True)
    (args.output / "metrics.json").write_text(json.dumps(dict(gates=gates, captures=report), indent=2), encoding="utf-8")
    if gates:
        model = joblib.load(args.base)
        model["psk_harmonic_gates"] = gates
        joblib.dump(model, args.output / "model.joblib", compress=3)


if __name__ == "__main__":
    main()
