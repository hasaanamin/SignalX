"""Classify a positioned IQ window using a locally trained AMC model."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .modulation import (
    FEATURES,
    LABELS,
    PROFILE,
    WINDOW,
    ModulationFeatures,
    WindowQualityError,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Trusted local model.joblib from train_modulation")
    parser.add_argument("--input", type=Path, required=True, help="One-dimensional complex .npy recording or raw .cf32")
    parser.add_argument("--sample-rate", type=int, required=True)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    if args.start < 0:
        parser.error("--start must be nonnegative")

    end = args.start + WINDOW
    if args.input.suffix.lower() == ".npy":
        recording = np.load(args.input, mmap_mode="r", allow_pickle=False)
        if recording.ndim != 1:
            parser.error("Expected a one-dimensional IQ recording")
        iq = recording[args.start:end]
    elif args.input.suffix.lower() == ".cf32":
        if args.input.stat().st_size % 8:
            parser.error("Raw complex64 file has an incomplete sample")
        with args.input.open("rb") as recording:
            recording.seek(args.start * 8)
            iq = np.fromfile(recording, dtype="<c8", count=WINDOW)
    else:
        parser.error("Expected an .npy or .cf32 file")

    result = dict(capture_id=str(args.input), sample_start=args.start, sample_end=end,
                  profile=PROFILE, label=None, confidence=None)
    if len(iq) < WINDOW:
        result.update(status="insufficient_data", sample_end=args.start + len(iq))
    else:
        try:
            features = ModulationFeatures().extract(iq, args.sample_rate)
        except WindowQualityError as exc:
            result.update(status="invalid_window", reason=str(exc))
        else:
            import joblib

            model = joblib.load(args.model)
            if (model["profile"], model["feature_names"], model["labels"]) != (PROFILE, FEATURES, LABELS):
                parser.error("Model feature contract differs from this classifier")
            scores = model["pipeline"].predict_proba(features[None, :])[0]
            winner = int(scores.argmax())
            confidence = float(scores[winner])
            accepted = confidence >= model["threshold"]
            result.update(status="classified" if accepted else "unknown",
                          label=str(model["pipeline"].classes_[winner]) if accepted else "unknown",
                          confidence=confidence, threshold=model["threshold"],
                          model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest())
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
