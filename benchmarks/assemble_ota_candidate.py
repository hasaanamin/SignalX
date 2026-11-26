"""Combine OTA estimators and set the QPSK gate on the development captures."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.evaluate_ota_modulation import capture_cases
from benchmarks.train_ota_coherent import capture_rows, channel_variants, feature_rows, synthetic
from benchmarks.train_ota_modulation import Rows
from signal_processing.classification.ota_features import PROFILE, QPSKScoreEnsemble, qpsk_features


def _load_validation(data, prior):
    cases = list(capture_cases(data, prior))
    raw_capture = feature_rows(capture_rows(cases, "val", 24))
    selected_capture = feature_rows(channel_variants(capture_rows(cases, "val", 24), "val"))
    generated = feature_rows(synthetic("val", 8))
    selected_generated = feature_rows(channel_variants(synthetic("val", 8), "val"))
    return Rows.merge((raw_capture, selected_capture, generated, selected_generated))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Base checkpoint with the QAM likelihood gates")
    parser.add_argument("--qpsk", type=Path, nargs="+", required=True, help="Compatible QPSK checkpoints")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    base = joblib.load(args.base)
    profiles = [joblib.load(path) for path in args.qpsk]
    if base["profile"] != PROFILE or any(
            (profile["profile"], profile["sklearn_version"]) != (PROFILE, base["sklearn_version"])
            for profile in profiles):
        raise ValueError("The input checkpoints use incompatible feature profiles")
    model = QPSKScoreEnsemble(profile["coherent_qpsk"]["model"] for profile in profiles)
    with threadpool_limits(1):
        val = _load_validation(args.data, args.prior)
        scores = model.predict_proba(qpsk_features(val.x))[:, 1]
    negative = val.label != "qpsk"
    positive = ~negative & (val.snr >= 0)
    thresholds = np.r_[np.arange(.025, 1.001, .005), 1.01]
    cutoff = next(value for value in thresholds if (scores[negative] >= value).mean() <= .05)
    if cutoff > 1:
        raise ValueError("The combined verifier could not meet its validation false-positive limit")
    accepted = scores >= cutoff
    metrics = dict(threshold=float(cutoff), required_max_false_acceptance=.05,
                   validation=dict(positive=int(positive.sum()), negative=int(negative.sum()),
                                   correctly_accepted=int((accepted & positive).sum()),
                                   false_accepts=int((accepted & negative).sum())))
    base["coherent_qpsk"] = dict(model=model, thresholds={"qpsk": float(cutoff)})
    base["qualified_labels"] = ()
    checkpoint = args.output / "model.joblib"
    joblib.dump(base, checkpoint, compress=3)
    with checkpoint.open("rb") as stream:
        metrics["model_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    (args.output / "calibration.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(metrics, flush=True)


if __name__ == "__main__":
    main()
