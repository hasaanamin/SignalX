"""Calibrate QAM order likelihood gates and check them on independent IQ."""

import argparse
import hashlib
import json
from dataclasses import asdict
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.evaluate_ota_modulation import capture_cases
from benchmarks.train_ota_coherent import synthetic
from signal_processing.classification.ota_features import COHERENT_SAMPLES
from signal_processing.classification.qam_likelihood import (
    QAMEvidence,
    match_qam_order,
    qam_evidence,
)

SJSU_FILES = {"bpsk": ("I_BPSK.csv.zip", "Q_BPSK.csv.zip"),
              "qpsk": ("I_QPSK.csv", "Q_QPSK.csv"),
              "16qam": ("Isamples_16QAM.csv", "Qsamples_16QAM.csv"),
              "64qam": ("I_64QAM.csv.zip", "Q_64QAM.csv.zip")}


def collect(rows):
    evidence = []
    for iq, label, snr, source in rows:
        fit = qam_evidence(iq)
        evidence.append(dict(label=label, snr_db=None if snr is None else float(snr), source=source,
                             evidence=None if fit is None else asdict(fit)))
    return evidence


def choose_gates(rows):
    gates = {}
    for label, order in (("16qam", 16), ("64qam", 64)):
        evidence = [row for row in rows if row["evidence"] and row["evidence"]["order"] == order]
        best = (-1, 0)
        for margin, variance, clock in product(
                (.001, .002, .004, .008, .02, .04), (.046, .075, .105, .15), (.035, .075, .12)):
            accepted = [row["label"] == label for row in evidence
                        if row["evidence"]["margin"] >= margin
                        and row["evidence"]["variance"] <= variance
                        and row["evidence"]["clock_strength"] >= clock]
            correct = sum(accepted)
            false = len(accepted) - correct
            score = (correct, -false)
            if accepted and correct / len(accepted) >= .90 and score > best:
                best = score
                gates[label] = dict(margin=margin, variance=variance, clock=clock)
    return gates


def iq_cases(root, prior, sjsu):
    for case in capture_cases(root, prior):
        start, stop = case["start"], case["stop"]
        for i in np.linspace(start, stop - COHERENT_SAMPLES, 6, dtype=int):
            yield case["iq"][i:i + COHERENT_SAMPLES], case["expected"] or "other", None, case["capture"]
    for name, components in SJSU_FILES.items():
        path = sjsu / f"{name}.npy"
        if path.is_file():
            iq = np.load(path, mmap_mode="r", allow_pickle=False)
        else:
            parts = [_read_sjsu_component(sjsu / file) for file in components]
            if parts[0].shape != parts[1].shape:
                raise ValueError(f"Mismatched I/Q lengths for SJSU {name}")
            iq = parts[0] + 1j * parts[1]
        if len(iq) < 2 * COHERENT_SAMPLES or iq.ndim != 1 or not np.iscomplexobj(iq):
            raise ValueError(f"Invalid SJSU {name} recording")
        for i in np.linspace(COHERENT_SAMPLES, len(iq) - COHERENT_SAMPLES, 24, dtype=int):
            yield iq[i:i + COHERENT_SAMPLES], name, None, f"sjsu_{name}"


def _read_sjsu_component(path):
    if path.suffix == ".zip":
        with ZipFile(path) as archive:
            values = archive.read(path.stem)
    else:
        values = path.read_bytes()
    return np.fromstring(values.strip().rstrip(b","), dtype=np.float32, sep=",")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--sjsu", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(1):
        validation = collect(synthetic("val", 18))
        gates = choose_gates(validation)
        test = collect(synthetic("test", 16))
        test.extend(collect(iq_cases(args.data, args.prior, args.sjsu)))
    totals = {}
    for row in test:
        evidence = QAMEvidence(**row["evidence"]) if row["evidence"] is not None else None
        predicted = match_qam_order(evidence, gates)
        scope = totals.setdefault(row["source"], dict(windows=0, qam_windows=0, correct=0, false=0))
        scope["windows"] += 1
        scope["qam_windows"] += row["label"] in ("16qam", "64qam")
        scope["correct"] += predicted == row["label"]
        scope["false"] += predicted is not None and predicted != row["label"]
        row["estimated"] = predicted
    checkpoint = joblib.load(args.model)
    checkpoint["qam_likelihood"] = gates
    destination = args.output / "model.joblib"
    joblib.dump(checkpoint, destination, compress=3)
    with destination.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    report = dict(model_sha256=digest, gates=gates, totals=totals, test=test)
    (args.output / "qam_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(gates, flush=True)
    for source, values in totals.items():
        print(source, values, flush=True)


if __name__ == "__main__":
    main()
