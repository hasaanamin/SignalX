"""Fit and validate a raw 10 MS/s verifier on physically recorded bursts."""

import argparse
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits

from benchmarks.replay_radcom_ota import SOURCE, measured_rows
from signal_processing.classification.ota_features import frame_features

TRAIN_GAINS = (4, 12, 20, 28)
VALIDATION_GAINS = (8, 24)
TEST_GAINS = (0, 16, 32)


def features(iq):
    return np.concatenate([frame_features(iq[start:start + 192]) for start in range(0, len(iq), 192)])


def known_rows(path, source, limit, rng):
    if source == "train":
        iq = np.load(path / "train_iq.npy", mmap_mode="r")
        with np.load(path / "train_rows.npz", allow_pickle=False) as metadata:
            labels = metadata["labels"].copy()
        ids = np.concatenate([rng.choice(np.flatnonzero(labels == label), limit, replace=False)
                              for label in np.unique(labels)])
        parts = iq[ids]
    else:
        with np.load(path, allow_pickle=False) as data:
            labels, snr = data["y"], data["snr"]
            ids = np.concatenate([rng.choice(np.flatnonzero((labels == label) & (snr >= -2)), limit, replace=False)
                                  for label in np.unique(labels)])
            parts = data["iq"][ids]
    return features(parts[:, 0] + 1j * parts[:, 1])


def select_thresholds(model, values, truth):
    probabilities = model.predict_proba(values)
    predicted = probabilities.argmax(1)
    thresholds = {}
    for label in ("bpsk", "other"):
        index = int(np.flatnonzero(model.classes_ == label)[0])
        target = truth == label
        for cutoff in np.arange(.50, 1., .01):
            accepts = (predicted == index) & (probabilities[:, index] >= cutoff)
            if (accepts & target).sum() >= 20 and (accepts & ~target).sum() / (~target).sum() <= .015:
                thresholds[label] = float(cutoff)
                break
    return thresholds


def replay(probabilities, classes, thresholds):
    votes = []
    for row in probabilities:
        index = row.argmax()
        label = classes[index]
        votes.append(label if row[index] >= thresholds.get(label, np.inf) else "defer")
    return Counter(votes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "indoor-train", "indoor-validation", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=320)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(28471)
    categories = dict(train=[], validation=[], test=[])
    gains = {gain: split for split, levels in (("train", TRAIN_GAINS), ("validation", VALIDATION_GAINS),
                                               ("test", TEST_GAINS)) for gain in levels}
    with threadpool_limits(2):
        for label, signal, gain, iq in measured_rows(args.data, args.frames, gains):
            categories[gains[gain]].append((label, signal, gain, features(iq)))
            print(f"Measured {label} {signal} at transmit gain {gain}", flush=True)
        inputs = {}
        for name, path in (("train", args.indoor_train), ("validation", args.indoor_validation)):
            indoor = known_rows(path, name, args.frames, rng)
            values = [indoor]
            labels = [np.full(len(indoor), "defer")]
            for label, _, _, rows in categories[name]:
                values.append(rows)
                labels.append(np.full(len(rows), "bpsk" if label.lower() == "bpsk" else "other"))
            inputs[name] = np.concatenate(values), np.concatenate(labels)
        model = ExtraTreesClassifier(n_estimators=180, min_samples_leaf=3, max_features=.7, n_jobs=2,
                                     random_state=92401, class_weight="balanced")
        model.fit(*inputs["train"])
        thresholds = select_thresholds(model, *inputs["validation"])
        report = dict(source=SOURCE, attribution="ANDRO Computational Solutions, LLC (CC BY-NC-SA 4.0)",
                      sample_rate_hz=10_000_000, raw_frames=len(inputs["train"][1]),
                      training_transmit_gains_db=TRAIN_GAINS, validation_transmit_gains_db=VALIDATION_GAINS,
                      thresholds=thresholds, test=[])
        for label, signal, gain, rows in categories["test"]:
            predictions = replay(model.predict_proba(rows), model.classes_, thresholds)
            result = dict(modulation=label, signal=signal, tx_gain_db=gain, frames=len(rows), predictions=predictions)
            report["test"].append(result)
            print(result, flush=True)
    joblib.dump(dict(model=model, thresholds=thresholds), args.output / "verifier.joblib", compress=3)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
