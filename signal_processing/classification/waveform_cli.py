"""Classify one file observation through the SignalX waveform decision API."""

import argparse
import json
from pathlib import Path

import numpy as np

from .receiver import WaveformClassifier, observation_samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--sample-rate", type=int, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--model", type=Path, help="Trusted standalone AMC checkpoint")
    parser.add_argument("--profile", choices=("auto", "standalone", "lte"), default="auto")
    args = parser.parse_args()
    count = observation_samples(args.sample_rate, args.profile)
    if args.start < 0 or count is None:
        parser.error("Use a nonnegative start and a supported rate of 1, 1.92 or 2 MS/s")
    if args.input.suffix.lower() == ".npy":
        recording = np.load(args.input, mmap_mode="r", allow_pickle=False)
        if recording.ndim != 1:
            parser.error("Expected a one-dimensional IQ recording")
        iq = recording[args.start:args.start + count]
    elif args.input.suffix.lower() == ".cf32":
        if args.input.stat().st_size % 8:
            parser.error("Raw IQ contains a partial complex64 sample")
        with args.input.open("rb") as handle:
            handle.seek(args.start * 8)
            iq = np.fromfile(handle, dtype="<c8", count=count)
    else:
        parser.error("Expected .npy or little-endian .cf32")
    decision = WaveformClassifier(args.model).classify_iq(iq, args.sample_rate, start_sample=args.start,
                                                          capture_id=str(args.input), profile=args.profile)
    print(json.dumps(decision.to_dict(), allow_nan=False))


if __name__ == "__main__":
    main()
