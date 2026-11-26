"""Calibrate square-QAM decisions using only recorded IQ and grouped holdouts."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from itertools import product
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.evaluate_ota_modulation import capture_cases, capture_partition
from benchmarks.replay_ota_scale import sjsu_cases
from benchmarks.train_ota_capture_verifier import migou_cases
from signal_processing.classification.ota_features import COHERENT_SAMPLES
from signal_processing.classification.qam_likelihood import QAMEvidence, match_qam_order, qam_evidence


def restore_migou_scale(iq):
    """Undo 128-sample peak normalization when the ADC lattice proves its divisor."""
    original = iq.reshape(-1, 128)
    recovered = original.copy()
    verified = np.zeros(len(original), dtype=bool)
    for start in range(0, len(original), 256):
        rows = original[start:start + 256]
        parts = np.concatenate((rows.real, rows.imag), axis=1).astype(np.float64)
        gaps = np.diff(np.sort(parts, axis=1), axis=1)
        least = np.where(gaps > 1e-7, gaps, np.inf).min(axis=1)
        divisors = np.rint(np.arange(1, 21) / least[:, None])
        lattice = divisors[:, :, None] * parts[:, None, :]
        error = np.abs(lattice - np.rint(lattice)).max(axis=2)
        possible = (error < .002) & (divisors >= 1) & (divisors <= 2**16)
        positions = np.flatnonzero(possible.any(axis=1))
        smallest = divisors[positions, possible.argmax(axis=1)[positions]]
        recovered[start + positions] *= smallest.astype(np.float32)[:, None]
        verified[start + positions] = True
    return recovered.reshape(-1), verified


def evidence_cases(data, prior, migou, count, restore_scale, check_halves):
    cases = [*capture_cases(data, prior), *sjsu_cases(data), *migou_cases(migou)]
    for case in cases:
        split = capture_partition(case)
        if split == "train" and not (check_halves and case["source"] == "MIGOU-MOD"):
            continue
        start, stop = case["start"], case["stop"]
        available = (stop - start) // COHERENT_SAMPLES
        offsets = start + COHERENT_SAMPLES * np.linspace(0, available - 1, min(count, available), dtype=int)
        iq = case["iq"]
        if restore_scale and case["source"] == "MIGOU-MOD":
            iq, verified = restore_migou_scale(iq)
            if not verified.all():
                frames = COHERENT_SAMPLES // 128
                valid_blocks = verified.reshape(-1, frames).all(1)
                offsets = offsets[valid_blocks[offsets // COHERENT_SAMPLES]]
            print(case["capture"], int(verified.sum()), "ADC divisors verified out of", len(verified), flush=True)
        evidence = [qam_evidence(iq[offset:offset + COHERENT_SAMPLES], check_halves=check_halves) for offset in offsets]
        if not evidence:
            continue
        yield case["capture"], case["expected"], split, evidence


def qualify_gates(cases, fit_carrier):
    gates = {}
    for order in (16, 64):
        label = f"{order}qam"
        positive, negative = [], []
        for _, expected, split, evidence in cases:
            if split not in ("train", "validation"):
                continue
            values = np.array([(row.margin, row.variance, row.clock_strength, row.carrier_strength)
                               if row and row.order == order else (-1., 1., 0., 0.) for row in evidence])
            (positive if expected == label else negative).append(values)
        if not positive or not negative:
            continue
        target = np.concatenate(positive)
        if not (target[:, 0] > 0).any():
            continue
        valid = target[target[:, 0] > 0]
        quantiles = np.linspace(0, 1, 10 if fit_carrier else 16)
        grids = [np.unique(np.r_[1e-6, np.quantile(valid[:, field], quantiles)]) for field in range(3)]
        low_carrier = np.unique(np.r_[1e-6, np.quantile(valid[:, 3], quantiles)]) if fit_carrier else [1e-6]
        high_carrier = np.unique(np.r_[1., np.quantile(valid[:, 3], quantiles)]) if fit_carrier else [1.]
        background = np.concatenate(negative)
        starts = np.cumsum([0, *[len(rows) for rows in negative[:-1]]])
        allowed = .035 * np.array([len(rows) for rows in negative])
        best = (0, 0)
        for margin, variance, clock in product(*grids):
            keep = (target[:, 0] >= margin) & (target[:, 1] <= variance) & (target[:, 2] >= clock)
            if keep.sum() < 5 or keep.sum() < best[0]:
                continue
            false = (background[:, 0] >= margin) & (background[:, 1] <= variance) & (background[:, 2] >= clock)
            for low, high in product(low_carrier, high_carrier):
                correct = int((keep & (target[:, 3] >= low) & (target[:, 3] <= high)).sum())
                if correct < 5 or correct < best[0]:
                    continue
                outside = false & (background[:, 3] >= low) & (background[:, 3] <= high)
                if np.any(np.add.reduceat(outside.astype(np.intp), starts) > allowed):
                    continue
                score = (correct, -int(outside.sum()))
                if score > best:
                    best = score
                    gates[label] = dict(margin=float(margin), variance=float(variance), clock=float(clock))
                    if fit_carrier:
                        gates[label].update(carrier_min=float(low), carrier_max=float(high))
    return gates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "prior", "migou", "base", "output"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    parser.add_argument("--windows", default=36, type=int)
    parser.add_argument("--restore-migou-scale", action="store_true")
    parser.add_argument("--fit-carrier-range", action="store_true")
    parser.add_argument("--check-halves", action="store_true", help="Require matched constellation orders on both halves")
    parser.add_argument("--reuse-evidence", type=Path, help="Reuse evidence from an earlier acquired-IQ run")
    args = parser.parse_args()
    if args.windows < 5:
        parser.error("Use at least five windows per acquisition")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.reuse_evidence:
        archived = json.loads(args.reuse_evidence.read_text(encoding="utf-8"))
        cases = [(row["capture"], row["expected"], row["split"],
                  [QAMEvidence(**x) if x else None for x in row["evidence"]]) for row in archived["by_recording"]]
    else:
        with threadpool_limits(1):
            cases = list(evidence_cases(args.data, args.prior, args.migou, args.windows,
                                        args.restore_migou_scale, args.check_halves))
    gates = qualify_gates(cases, args.fit_carrier_range)
    records = []
    for name, truth, split, evidence in cases:
        counts = Counter(match_qam_order(row, gates) or "declined" for row in evidence)
        print(name, truth, split, dict(counts), flush=True)
        records.append(dict(capture=name, expected=truth, split=split, accepted=counts,
                            evidence=[asdict(row) if row else None for row in evidence]))
    report = dict(gates=gates, by_recording=records, restored_migou_scale=args.restore_migou_scale,
                  reused_evidence=str(args.reuse_evidence) if args.reuse_evidence else None)
    if gates:
        model = joblib.load(args.base)
        model["qam_likelihood"] = gates
        model["qam_check_halves"] = args.check_halves
        path = args.output / "model.joblib"
        joblib.dump(model, path, compress=3)
        report["model_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
