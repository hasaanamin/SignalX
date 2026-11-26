"""Fit a coherent verifier using only separated, contiguous SDR recordings."""

import argparse
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits

from benchmarks.evaluate_ota_modulation import capture_cases, capture_partition
from benchmarks.replay_ota_scale import sjsu_cases
from benchmarks.train_ota_coherent import fit_qpsk
from benchmarks.train_ota_modulation import Rows
from signal_processing.classification.ota_features import (
    COHERENT_SAMPLES,
    PROFILE,
    coherent_features,
)
from signal_processing.classification.waveform_features import LABELS


def migou_cases(directory):
    frames = COHERENT_SAMPLES // 128
    for path in sorted(directory.glob("*.npz")):
        with np.load(path, allow_pickle=False) as capture:
            rows = capture["rows"].reshape(-1, frames)
            expected = rows[:, :1] + np.arange(frames)
            if not np.array_equal(rows, expected):
                raise ValueError(f"Noncontiguous publisher rows in {path}")
            raw = capture["iq"]
            iq = (raw[:, 0] + 1j * raw[:, 1]).reshape(-1)
            distance = str(capture["distance"]).removeprefix("ota_")
            modulation = str(capture["modulation"]).lower()
            label = {"qam16": "16qam", "qam64": "64qam"}.get(modulation, modulation)
            yield dict(source="MIGOU-MOD", capture=path.stem, group=distance, expected=label,
                       iq=iq, start=0, stop=len(iq), sha256=str(capture["archive_sha256"]),
                       measured_full_band_snr_db=None,
                       average_capture_snr_db={"1m": 37, "6m": 22}[distance])


def measure(case, limit):
    size = COHERENT_SAMPLES
    start, stop, iq = case["start"], case["stop"], case["iq"]
    count = (stop - start) // size
    if count < 1:
        raise ValueError(f"No contiguous observation in {case['capture']}")
    offsets = start + size * np.linspace(0, count - 1, min(limit, count), dtype=int)
    features = []
    for begin in range(0, len(offsets), 8):
        values = np.stack([iq[offset:offset + size] for offset in offsets[begin:begin + 8]])
        features.extend(coherent_features(values))
    level = case["measured_full_band_snr_db"]
    return Rows(np.array(features), np.full(len(offsets), case["expected"] or "gaussian"),
                np.full(len(offsets), np.nan if level is None else level),
                np.full(len(offsets), f"{case['source']}/{case['capture']}"))


def decision_table(estimator, validation):
    probabilities = estimator.predict_proba(validation.x)
    winner = probabilities.argmax(1)
    thresholds = {}
    for i, label in enumerate(estimator.classes_):
        if label not in LABELS:
            continue
        true = validation.label == label
        for threshold in np.linspace(.50, 1., 101):
            accepted = (winner == i) & (probabilities[:, i] >= threshold)
            if (accepted.sum() >= 5 and (true[accepted]).mean() >= .90
                    and accepted[~true].mean() <= .035):
                thresholds[label] = float(threshold)
                break
    return thresholds


def replay(estimator, features, thresholds):
    scores = estimator.predict_proba(features.x)
    winner = scores.argmax(1)
    top = estimator.classes_[winner]
    accepts = scores[np.arange(len(scores)), winner] >= np.array([thresholds.get(label, np.inf) for label in top])
    truth = features.label[0]
    return {"windows": len(top), "top_correct": int((top == truth).sum()), "top": Counter(top.tolist()),
            "accepted": Counter(np.where(accepts, top, "declined").tolist()),
            "correct_accepted": int((accepts & (top == truth)).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--migou", type=Path, help="Optional capture groups containing only consecutive MIGOU rows")
    parser.add_argument("--base", type=Path, help="A short-frame checkpoint trained on captured IQ")
    parser.add_argument("--prefer-coherent", nargs="*", choices=LABELS, default=(),
                        help="Allow statistically gated long observations to replace confident short estimates")
    parser.add_argument("--qpsk-focus", action="store_true", help="Fit a weak-QPSK verifier on recorded captures")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--windows", type=int, default=48)
    args = parser.parse_args()
    if args.windows < 5:
        parser.error("Use at least five windows per capture")
    if args.prefer_coherent and not args.base:
        parser.error("Use --base when packaging preferred coherent labels")
    args.output.mkdir(parents=True, exist_ok=True)
    cases = [*capture_cases(args.data, args.prior), *sjsu_cases(args.data)]
    if args.migou:
        captures = list(migou_cases(args.migou))
        if len(captures) != 22:
            raise ValueError("Expected all 22 MIGOU-MOD capture groups")
        cases.extend(captures)
    with threadpool_limits(1):
        features = [measure(case, args.windows) for case in cases]
        splits = {split: Rows.merge([row for case, row in zip(cases, features) if capture_partition(case) == split])
                  for split in ("train", "validation")}
        train, validation = splits["train"], splits["validation"]
        estimator = ExtraTreesClassifier(n_estimators=160, max_features=.7, min_samples_leaf=2,
                                         class_weight="balanced", n_jobs=1, random_state=31097)
        estimator.fit(train.x, train.label)
        thresholds = decision_table(estimator, validation)
        verifier = None
        qpsk_report = None
        if args.qpsk_focus:
            test = Rows.merge([row for case, row in zip(cases, features) if capture_partition(case) == "test"])
            verifier, qpsk_report = fit_qpsk(train, validation, test, 1)
        report = []
        for case, row in zip(cases, features):
            result = replay(estimator, row, thresholds)
            record = {key: value for key, value in case.items() if key != "iq"}
            report.append({**record, "split": capture_partition(case), **result})
            print(capture_partition(case), case["source"], case["capture"], case["expected"],
                  dict(result["accepted"]), flush=True)
    coherent = dict(model=estimator, thresholds=thresholds)
    joblib.dump(coherent, args.output / "verifier.joblib", compress=3)
    if args.base:
        artifact = joblib.load(args.base)
        if (artifact.get("profile") != PROFILE or artifact.get("coherent") or artifact.get("qam_likelihood")):
            raise ValueError("Expected a compatible, short-frame-only checkpoint")
        artifact["coherent"] = coherent
        if verifier:
            artifact["coherent_qpsk"] = verifier
        if not set(args.prefer_coherent) <= thresholds.keys():
            raise ValueError("Every preferred label must pass validation calibration")
        artifact["preferred_coherent_labels"] = tuple(args.prefer_coherent)
        artifact["qualified_labels"] = ()
        joblib.dump(artifact, args.output / "model.joblib", compress=3)
    (args.output / "metrics.json").write_text(json.dumps({"training_windows": len(train.x),
                                                         "thresholds": thresholds,
                                                         "qpsk_verifier": qpsk_report,
                                                         "captures": report}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
