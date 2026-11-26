"""Replay documented USRP captures from the RadarComm OTA dataset."""

import argparse
import ast
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from signal_processing.classification.ota_features import frame_features
from signal_processing.classification.receiver import WaveformClassifier

SOURCE = "https://github.com/ANDROComputationalSolutions/RadarCommDataset"
SIGNALS = (
    ("AM-DSB", "AM radio"), ("AM-SSB", "AM radio"), ("ASK", "short-range"), ("BPSK", "SATCOM"),
    ("FMCW", "Radar Altimeter"), ("PULSED", "Air-Ground-MTI"), ("PULSED", "Airborne-detection"),
    ("PULSED", "Airborne-range"), ("PULSED", "Ground mapping"),
)
GAINS = tuple(range(0, 33, 4))
FRAMES_PER_CAPTURE = 7000


def recorded_batch(data, path, ids, selected):
    """Read the publisher's contiguous arrays, checking their numbered frame order."""
    ids = sorted(ids, key=lambda key: int(key.rsplit("'", 2)[1]))
    first, last = (data[ids[index]] for index in (0, -1))
    start, end = first.id.get_offset(), last.id.get_offset()
    if (first.shape == last.shape == (256,) and first.dtype == last.dtype == np.dtype("<f4")
            and start is not None and end is not None and 0 <= end - start <= 20_000_000
            and (end - start) % 1024 == 0):
        blocks = np.memmap(path, mode="r", dtype="<f4", offset=start, shape=((end - start) // 1024 + 1, 256))
        magnitude = np.abs(blocks)
        # HDF5 metadata pages are interspersed with the RF payload. Match the
        # numbered HDF5 data members before using the memory-mapped payload.
        valid = ((magnitude < 100).all(1) & ((magnitude > 1e-8).sum(1) >= 200))
        if valid.sum() == len(ids):
            positions = np.flatnonzero(valid)
            checks = np.linspace(0, len(ids) - 1, min(13, len(ids)), dtype=int)
            if all(np.array_equal(blocks[positions[i]], data[ids[i]][:]) for i in checks):
                index = {key: i for i, key in enumerate(ids)}
                return np.asarray(blocks[positions[[index[key] for key in selected]]])
    return np.stack([data[key][:] for key in selected])


def measured_rows(path, limit, gains):
    rng = np.random.default_rng(20391)
    groups = defaultdict(list)
    with h5py.File(path, "r") as data:
        if len(data) == len(SIGNALS) * len(GAINS) * FRAMES_PER_CAPTURE:
            for modulation, signal in SIGNALS:
                for gain in set(gains).intersection(GAINS):
                    groups[modulation, signal, gain] = sorted(str((modulation, signal, str(gain), str(index)))
                                                               for index in range(FRAMES_PER_CAPTURE))
        else:
            for key in data:
                modulation, signal, gain, _ = ast.literal_eval(key)
                if int(gain) in gains:
                    groups[modulation, signal, int(gain)].append(key)
        for (modulation, signal, gain), ids in sorted(groups.items()):
            selected = rng.choice(ids, min(limit, len(ids)), replace=False)
            parts = recorded_batch(data, path, ids, selected)
            if parts.shape[1:] != (256,):
                raise ValueError("Unexpected RadarComm OTA IQ frame layout")
            yield modulation, signal, gain, parts[:, :128] + 1j * parts[:, 128:]


def replay(entries, measurement):
    label, signal, gain, iq = measurement
    expected = "bpsk" if label.lower() == "bpsk" else "declined"
    by_model = {}
    for name, (entry, verifier) in entries.items():
        estimator = entry["model"]
        outcomes = Counter()
        pending = np.ones(len(iq), dtype=bool)
        if verifier is not None:
            scores = verifier["model"].predict_proba(frame_features(iq))
            for i, row in enumerate(scores):
                prediction, _, accepted = WaveformClassifier._ota_decision(verifier, row)
                if accepted:
                    pending[i] = False
                    outcomes["declined" if prediction == "other" else prediction] += 1
        remaining = iq[pending]
        for start in range(0, len(remaining), 64):
            part = remaining[start:start + 64]
            for scores in estimator.predict_iq_proba(part):
                prediction, _, accepted = WaveformClassifier._ota_decision(entry, scores)
                outcomes[prediction if accepted else "declined"] += 1
        by_model[name] = dict(correct=outcomes[expected], predictions=dict(outcomes))
    return dict(modulation=label, signal=signal, expected=expected, tx_gain_db=gain, frames=len(iq), models=by_model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--frames", type=int, default=64)
    parser.add_argument("--gain", nargs="+", type=int, default=(0, 4, 8, 16, 32),
                        help="Published transmit gain settings in dB")
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("Use a positive number of frames per group")
    torch.set_num_threads(2)
    models = {str(path): joblib.load(path) for path in args.model}
    entries = {path: (bundle["models"][128], bundle.get("raw_rate_verifiers", {}).get(10_000_000))
               for path, bundle in models.items()}
    with threadpool_limits(2):
        captures = []
        for group in measured_rows(args.data, args.frames, args.gain):
            result = replay(entries, group)
            captures.append(result)
            print(result, flush=True)
    report = dict(source=SOURCE, attribution="ANDRO Computational Solutions, LLC, RadarCommDataset (CC BY-NC-SA 4.0)",
                  sample_rate_hz=10_000_000, frame_length=128,
                  model_hashes={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in args.model},
                  results=captures)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
