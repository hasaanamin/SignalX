"""Classify one file observation through the SignalX waveform decision API."""

import argparse
import json
from pathlib import Path

import numpy as np

from signal_processing.capture.iq_recording import open_sigmf

from .receiver import WaveformClassifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--sample-rate", type=int, help="Required for raw CF32 and NumPy recordings")
    parser.add_argument("--start", type=int, default=0, help="Sample offset from the start of the file")
    parser.add_argument("--model", type=Path, help="Trusted standalone AMC checkpoint")
    parser.add_argument("--profile", choices=("auto", "standalone", "lte"), default="auto")
    args = parser.parse_args()
    suffix = args.input.suffix.lower()
    rate, origin = args.sample_rate, 0
    if suffix == ".sigmf-meta":
        recording, recorded_rate, origin, _ = open_sigmf(args.input)
        if rate is not None and rate != recorded_rate:
            parser.error("The requested sample rate differs from the SigMF recording metadata")
        rate = recorded_rate
    if rate is None:
        parser.error("Supply --sample-rate for a recording without SigMF metadata")
    classifier = WaveformClassifier(args.model)
    count = classifier.capture_samples(rate, args.profile)
    if args.start < 0 or count is None:
        parser.error("Use a nonnegative start and a sample rate supported by this observation profile")
    if suffix == ".sigmf-meta":
        iq = recording[args.start:args.start + count]
    elif suffix == ".npy":
        recording = np.load(args.input, mmap_mode="r", allow_pickle=False)
        if recording.ndim != 1:
            parser.error("Expected a one-dimensional IQ recording")
        iq = recording[args.start:args.start + count]
    elif suffix == ".cf32":
        if args.input.stat().st_size % 8:
            parser.error("Raw IQ contains a partial complex64 sample")
        with args.input.open("rb") as handle:
            handle.seek(args.start * 8)
            iq = np.fromfile(handle, dtype="<c8", count=count)
    else:
        parser.error("Expected .sigmf-meta, .npy, or little-endian .cf32")
    decision = classifier.classify_iq(iq, rate, start_sample=origin + args.start,
                                      capture_id=str(args.input), profile=args.profile)
    print(json.dumps(decision.to_dict(), allow_nan=False))


if __name__ == "__main__":
    main()
