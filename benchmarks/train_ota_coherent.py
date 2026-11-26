"""Fit a long-observation AMC candidate and replay disjoint raw SDR captures."""

import argparse
import hashlib
import json
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits

from benchmarks.evaluate_ota_modulation import capture_cases
from benchmarks.train_ota_modulation import Rows, _evaluate, _validation_thresholds
from benchmarks.train_waveform_classifier import waveform
from signal_processing.classification.ota_features import (
    COHERENT_SAMPLES,
    PROFILE,
    coherent_features,
    qpsk_features,
)
from signal_processing.classification.waveform_features import LABELS

CONTROLS = ("256qam", "2msk", "am", "mixed", "noise", "tone", "gaussian")
LEVELS = (-6, 0, 3, 8, 14, 22)


def synthetic(split, parents):
    rng = np.random.default_rng([49973, ("train", "val", "test").index(split)])
    offsets = np.arange(COHERENT_SAMPLES)
    for label in LABELS + CONTROLS:
        for _ in range(parents):
            occupied = rng.integers(55_000, 320_000)
            phase = rng.uniform(-np.pi, np.pi)
            carrier = rng.uniform(-.2, .2)
            if label in ("noise", "gaussian"):
                clean = rng.normal(size=len(offsets)) + 1j * rng.normal(size=len(offsets))
                if label == "gaussian":
                    shape = np.abs(np.fft.fftfreq(len(clean))) < occupied / 1e6
                    clean = np.fft.ifft(np.fft.fft(clean) * shape)
            else:
                clean = waveform(label, "reference", len(offsets), occupied, rng.integers(2**31), None)
                if rng.random() < .65:
                    echo = rng.integers(1, 12)
                    clean[echo:] += (rng.uniform(.04, .4) * np.exp(1j * rng.uniform(-np.pi, np.pi))
                                     * clean[:-echo])
            clean *= np.exp(1j * phase + 2j * np.pi * carrier * offsets)
            clean /= np.sqrt(np.mean(np.abs(clean)**2))
            for snr in rng.choice(LEVELS, 3, replace=False):
                noise = rng.standard_normal((2, len(offsets)), dtype=np.float32)
                signal = clean + (noise[0] + 1j * noise[1]) * np.sqrt(10.**(-snr / 10) / 2)
                yield signal.astype(np.complex64), label, snr, "synthetic"


def _partition(case):
    if case["source"] == "CTTC":
        # Keep both the transmitter setting and all windows from a frequency
        # group together, including its Gaussian controls.
        frequency = case["group"].split("_")[0]
        return {"f433": "train", "f708": "val", "f2450": "test"}[frequency]
    if case["source"] == "Villa":
        return {"TX3": "train", "TX4": "val", "TX5": "test", "TX6": "test"}[case["group"]]
    return "test"


def capture_rows(cases, split, windows):
    for case in cases:
        if _partition(case) != split:
            continue
        point = case["start"]
        available = (case["stop"] - point) // COHERENT_SAMPLES
        starts = point + COHERENT_SAMPLES * np.linspace(
            0, available - 1, min(available, windows), dtype=int)
        for offset in starts:
            iq = case["iq"][offset:offset + COHERENT_SAMPLES]
            snr = case["measured_full_band_snr_db"]
            yield iq, case["expected"] or "gaussian", np.nan if snr is None else snr, case["capture"]


def feature_rows(group):
    batches = []
    rows, label, snr, source = [], [], [], []
    for samples, kind, level, capture in group:
        rows.append(samples)
        label.append(kind)
        snr.append(level)
        source.append(capture)
        if len(rows) == 16:
            batches.append(Rows(coherent_features(np.stack(rows)), np.array(label), np.array(snr),
                                np.array(source)))
            rows, label, snr, source = [], [], [], []
    if rows:
        batches.append(Rows(coherent_features(np.stack(rows)), np.array(label), np.array(snr),
                            np.array(source)))
    return Rows.merge(batches)


def channel_variants(rows, split):
    """Add the receive filter applied by a Spectrum channel selection."""
    rng = np.random.default_rng([49885, ("train", "val", "test").index(split)])
    frequency = np.fft.fftfreq(COHERENT_SAMPLES)
    phasor = np.exp(2j * np.pi * frequency)
    for iq, label, snr, source in rows:
        spectrum = np.fft.fft(iq - iq.mean())
        if source.startswith("f") and "prefix" in source:
            # CTTC IQ already uses the known channel center.
            center = 0.
            radius = .1875
        else:
            power = np.abs(spectrum)**2
            excess = np.maximum(power - 3 * np.median(power), 0)
            center = np.angle(excess @ phasor) / (2 * np.pi)
            radius = rng.uniform(.13, .235)
        distance = np.abs((frequency - center + .5) % 1 - .5)
        response = np.clip((radius + .0075 - distance) / .015, 0, 1)
        output = np.fft.ifft(spectrum * response).astype(np.complex64)
        yield output, label, snr, f"{source}_channelized"


def projected_channel_variants(rows):
    """Represent a prefiltered capture whose wider feature bands have saturated."""
    result = [rows]
    bands = rows.x[:, 1:].reshape(len(rows.x), -1, 10)
    for last_band in range(1, bands.shape[1] - 1):
        projected = bands.copy()
        projected[:, last_band + 1:] = bands[:, last_band:last_band + 1]
        values = np.column_stack((rows.x[:, 0], projected.reshape(len(projected), -1)))
        result.append(Rows(values, rows.label, rows.snr,
                           np.char.add(rows.source, f"_limited_{last_band}")))
    return Rows.merge(result)


def fit_qpsk(train, validation, test, jobs):
    model = ExtraTreesClassifier(n_estimators=140, min_samples_leaf=3, max_features=.7,
                                 n_jobs=jobs, random_state=80)
    positives = train.label == "qpsk"
    weights = np.where(np.char.startswith(train.source, "synthetic"), 1., 1.75)
    weights *= np.where(positives, 2., 1.)
    model.fit(qpsk_features(train.x), np.where(positives, "qpsk", "other"), sample_weight=weights)
    model.n_jobs = 1
    winner = np.flatnonzero(model.classes_ == "qpsk")[0]
    validation_scores = model.predict_proba(qpsk_features(validation.x))[:, winner]
    negatives = validation.label != "qpsk"
    cutoffs = np.r_[np.arange(.025, 1.001, .005), 1.01]
    cutoff = next(value for value in cutoffs if (validation_scores[negatives] >= value).mean() <= .035)
    if cutoff > 1:
        raise ValueError("The QPSK verifier could not meet its validation false-positive limit")
    test_scores = model.predict_proba(qpsk_features(test.x))[:, winner]
    known, issued = test.label == "qpsk", test_scores >= cutoff
    metrics = {}
    for capture in np.unique(test.source):
        scope = test.source == capture
        metrics[capture] = dict(positives=int((scope & known).sum()),
                                correct=int((scope & known & issued).sum()),
                                negatives=int((scope & ~known).sum()),
                                false_accepts=int((scope & ~known & issued).sum()))
    metrics["validation_false_accept_rate"] = float((validation_scores[negatives] >= cutoff).mean())
    return dict(model=model, thresholds={"qpsk": float(cutoff)}), metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--short", type=Path, help="Optional compatible short-frame checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parents", type=int, default=24)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--qpsk-focus", action="store_true",
                        help="Add a weak-QPSK verifier to a checkpoint with a coherent estimator")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--channel-variants", action="store_true",
                          help="Include the Spectrum receive filter when training the QPSK verifier")
    variants.add_argument("--projection-variants", action="store_true",
                          help="Include saturated wideband features when training the QPSK verifier")
    args = parser.parse_args()
    if args.parents < 8 or args.jobs < 1:
        parser.error("Use at least eight parents per class and a positive thread count")
    if (args.channel_variants or args.projection_variants) and not args.qpsk_focus:
        parser.error("Channel variants require --qpsk-focus")
    args.output.mkdir(exist_ok=True, parents=True)
    cases = list(capture_cases(args.data, args.prior))
    with threadpool_limits(1, user_api="blas"):
        features = {}
        for split in ("train", "val", "test"):
            count = args.parents if split == "train" else (
                8 if args.qpsk_focus else args.parents // 2)
            generated = feature_rows(synthetic(split, count))
            capture = feature_rows(capture_rows(cases, split, 24 if args.qpsk_focus else 36))
            batches = [generated, capture]
            if args.channel_variants:
                filtered = channel_variants(capture_rows(cases, split, 24), split)
                batches += [feature_rows(filtered)]
                varied = channel_variants(synthetic(split, count), split)
                batches += [feature_rows(varied)]
            features[split] = Rows.merge(batches)
            if args.projection_variants:
                features[split] = projected_channel_variants(features[split])
            print(f"{split} | {len(generated.label)} synthetic and {len(capture.label)} SDR windows",
                  flush=True)
        train = features["train"]
        validation = features["val"]
        test = features["test"]
        checkpoint = joblib.load(args.base)
        if checkpoint["profile"] != PROFILE or checkpoint["sklearn_version"] != version("scikit-learn"):
            raise ValueError("The base model uses a different classifier contract")
        if args.short:
            short = joblib.load(args.short)
            if (short["profile"], short["sklearn_version"]) != (PROFILE, checkpoint["sklearn_version"]):
                raise ValueError("The short model uses a different classifier contract")
            if short["models"].keys() & checkpoint["models"].keys():
                raise ValueError("Two estimators were supplied for the same frame length")
            checkpoint["models"].update(short["models"])
        if args.qpsk_focus:
            if "coherent" not in checkpoint:
                raise ValueError("Use a checkpoint with a coherent estimator as the base")
            checkpoint["coherent_qpsk"], metrics = fit_qpsk(train, validation, test, args.jobs)
        else:
            model = ExtraTreesClassifier(n_estimators=130, max_features=.65, min_samples_leaf=2,
                                         n_jobs=args.jobs, random_state=49973)
            # Weight RF windows without letting one trace determine the decision surface.
            counts = Counter(train.source)
            weights = np.array([1. if source == "synthetic" else 72 / counts[source]
                                for source in train.source])
            model.fit(train.x, train.label, sample_weight=weights)
            model.n_jobs = 1
            thresholds = _validation_thresholds(model, validation)
            checkpoint["coherent"] = dict(model=model, thresholds=thresholds)
            metrics = _evaluate(model, test, thresholds)
        checkpoint["qualified_labels"] = ()
        destination = args.output / "model.joblib"
        joblib.dump(checkpoint, destination, compress=3)
    with destination.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    details = dict(model_sha256=digest, coherent_samples=COHERENT_SAMPLES,
                   capture_partitions={case["capture"]: _partition(case) for case in cases},
                   capture_sha256={case["capture"]: case["sha256"] for case in cases}, test=metrics)
    (args.output / "metrics.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    for capture, items in metrics.items():
        detail = items if args.qpsk_focus else {
            name: value for name, value in items["all"].items() if "confusion" not in name
        }
        print(capture, detail, flush=True)


if __name__ == "__main__":
    main()
