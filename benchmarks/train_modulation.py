"""Generate grouped TorchSig IQ and train the offline SignalX modulation baseline."""

import argparse
import hashlib
import json
import math
import platform
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from generate_torchsig_detector_dataset import (
    build_waveform,
    import_torchsig_builders,
    power,
    write_json,
)
from signal_processing.classification.modulation import (
    FEATURES,
    LABELS,
    PROFILE,
    SAMPLE_RATE,
    WINDOW,
    ModulationFeatures,
)

SNRS = (-10, -5, 0, 5, 10, 15, 20)
CONTROL_SNRS = (0, 10, 20)
CONTROLS = ("noise", "tone", "2fsk", "ofdm-64")
UNSEEN_CONTROLS = ("8psk", "4gfsk")
NUISANCE = ("bandwidth_hz", "snr_db", "gain_db", "phase_rad", "cfo_hz", "clock_ppm",
            "fractional_delay", "echo_delay", "echo_magnitude", "echo_phase_rad")


def parent_groups(groups, controls, seed):
    """Split parents before drawing payloads, channel variants or crops."""
    for label_index, label in enumerate(LABELS + CONTROLS + UNSEEN_CONTROLS):
        if label in LABELS:
            order = np.random.default_rng([seed, label_index, 0]).permutation(groups)
            first, second = round(.70 * groups), round(.85 * groups)
            partitions = (("train", order[:first]), ("validation", order[first:second]),
                          ("test", order[second:]))
        elif label in CONTROLS:
            partitions = (("validation", range(controls)), ("test", range(controls, 2 * controls)))
        else:
            partitions = (("test", range(controls)),)
        for split, indices in partitions:
            for parent_index in indices:
                yield label, split, label_index, int(parent_index)


def channel_crop(parent, start, rng):
    """Apply a shared nuisance distribution to all waveform families."""
    phase = rng.uniform(-np.pi, np.pi)
    gain_db = rng.uniform(-24, -12)
    cfo = rng.uniform(-5000, 5000)
    ppm = rng.uniform(-40, 40)
    delay = rng.uniform(0, 1)
    echo_delay = int(rng.integers(1, 6))
    echo_magnitude = rng.uniform(.08, .25) if rng.random() < .5 else 0.
    echo_phase = rng.uniform(-np.pi, np.pi)
    time = np.arange(WINDOW)
    points = start + delay + time * (1 + ppm * 1e-6)
    indices = np.arange(len(parent))
    direct = np.interp(points, indices, parent)
    echo = np.interp(points - echo_delay, indices, parent)
    iq = (direct + echo_magnitude * np.exp(1j * echo_phase) * echo)
    iq *= np.exp(1j * (phase + 2 * np.pi * cfo * time / SAMPLE_RATE))
    params = dict(gain_db=gain_db, phase_rad=phase, cfo_hz=cfo, clock_ppm=ppm,
                  fractional_delay=delay, echo_delay=echo_delay, echo_magnitude=echo_magnitude,
                  echo_phase_rad=echo_phase)
    return iq / np.sqrt(power(iq)), params


def build_corpus(output, groups, controls, crops, seed):
    builders = import_torchsig_builders()
    extractor = ModulationFeatures()
    parents = list(parent_groups(groups, controls, seed))
    total = sum(crops * len(SNRS) if label in LABELS else (1 if label == "noise" else len(CONTROL_SNRS))
                for label, *_ in parents)
    matrix = np.empty((total, len(FEATURES)))
    rows = []
    timings = []
    payload_hashes = set()
    waveform_seeds = set()
    stride = WINDOW + 64
    iq_file = np.lib.format.open_memmap(output / "iq.npy", mode="w+", dtype="<c8",
                                       shape=(total, WINDOW))
    with (output / "manifest.jsonl").open("x", encoding="utf-8", newline="\n") as manifest:
        for group_number, (label, split, label_index, parent_index) in enumerate(parents, 1):
            parent_id = f"{label}-{parent_index:05d}"
            sequence = np.random.SeedSequence([seed, label_index, parent_index, 1])
            payload_sequence, channel_sequence = sequence.spawn(2)
            rng = np.random.default_rng(channel_sequence)
            waveform_seed = int(payload_sequence.generate_state(1)[0])
            if waveform_seed in waveform_seeds:
                raise ValueError("Waveform seed collision")
            waveform_seeds.add(waveform_seed)
            bandwidth = int(rng.integers(80_000, 180_001))
            crop_count = crops if label in LABELS else 1
            snrs = SNRS if label in LABELS else CONTROL_SNRS
            parent_hash = None
            provenance = None
            parent = None
            tone_frequency = None
            if label != "noise":
                parent, provenance = build_waveform(label, crop_count * stride + 512,
                                                    bandwidth, SAMPLE_RATE, waveform_seed, builders)
                if label == "tone":
                    tone_frequency = rng.uniform(10_000, 75_000) * rng.choice([-1, 1])
                    parent *= np.exp(2j * np.pi * tone_frequency * np.arange(len(parent)) / SAMPLE_RATE)
                parent_hash = hashlib.sha256(parent.astype("<c8").tobytes()).hexdigest()
                if parent_hash in payload_hashes:
                    raise ValueError("Duplicate parent waveform")
                payload_hashes.add(parent_hash)
            for crop in range(crop_count):
                start = 224 + crop * stride
                if parent is not None:
                    clean, nuisance = channel_crop(parent, start, rng)
                else:
                    clean, nuisance, snrs = None, {"gain_db": rng.uniform(-24, -12)}, (None,)
                for snr in snrs:
                    noise_seed = int(rng.integers(0, 2**63, dtype=np.int64))
                    noise_rng = np.random.default_rng(noise_seed)
                    noise = noise_rng.standard_normal(WINDOW) + 1j * noise_rng.standard_normal(WINDOW)
                    noise /= np.sqrt(power(noise))
                    mixed = noise if clean is None else clean + noise * 10**(-snr / 20)
                    iq = (mixed * 10**(nuisance["gain_db"] / 20)).astype("<c8")
                    index = len(rows)
                    iq_file[index] = iq
                    before = perf_counter()
                    matrix[index] = extractor.extract(iq, SAMPLE_RATE)
                    timings.append((perf_counter() - before) * 1000)
                    row = dict(row=index, label=label, split=split, parent_id=parent_id,
                               parent_sha256=parent_hash, waveform_seed=waveform_seed,
                               noise_seed=noise_seed, sample_rate_hz=SAMPLE_RATE,
                               bandwidth_hz=bandwidth if parent is not None else None,
                               tone_offset_hz=tone_frequency,
                               snr_db=snr, crop_parent_start=start if parent is not None else None,
                               **nuisance)
                    if crop == 0 and snr == snrs[0]:
                        row["generator_metadata"] = provenance
                    manifest.write(json.dumps(row, allow_nan=False) + "\n")
                    rows.append(row)
            if group_number % 25 == 0 or group_number == len(parents):
                iq_file.flush()
                manifest.flush()
                print(f"Generated {group_number}/{len(parents)} parents and {len(rows)}/{total} windows", flush=True)
    if len(rows) != total or len({row["noise_seed"] for row in rows}) != total:
        raise ValueError("Unexpected corpus count or repeated noise seed")
    np.savez_compressed(output / "features.npz", matrix=matrix, names=np.asarray(FEATURES))
    return matrix, rows, np.percentile(timings, [50, 95, 99]).tolist()


def classification_metrics(expected, predicted):
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

    confusion = confusion_matrix(expected, predicted, labels=LABELS)
    return dict(windows=len(expected), accuracy=accuracy_score(expected, predicted),
                macro_f1=f1_score(expected, predicted, labels=LABELS, average="macro", zero_division=0),
                confusion_matrix=confusion.tolist(),
                per_class={label: values for label, values in classification_report(
                    expected, predicted, labels=LABELS, output_dict=True, zero_division=0).items()
                    if label in LABELS})


def choose_threshold(known):
    """Minimize development false acceptance subject to 90% known coverage."""
    return float(np.sort(known)[len(known) - math.ceil(.90 * len(known))])


def train(output, matrix, rows, seed, trees, jobs, feature_timing):
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import f1_score
    from sklearn.pipeline import make_pipeline

    labels = np.array([row["label"] for row in rows])
    splits = np.array([row["split"] for row in rows])
    snrs = np.array([np.nan if row["snr_db"] is None else row["snr_db"] for row in rows])
    known = np.isin(labels, LABELS)
    train_rows, validation, test = [known & (splits == split) for split in ("train", "validation", "test")]
    dev_controls = ~known & (splits == "validation")
    test_controls = ~known & (splits == "test")
    tuning = []
    best = None
    best_score = -1.
    for depth in (12, 20, None):
        for leaf in (2, 4):
            before = perf_counter()
            candidate = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                      RandomForestClassifier(n_estimators=trees, max_depth=depth,
                                                             min_samples_leaf=leaf, n_jobs=jobs,
                                                             random_state=seed))
            candidate.fit(matrix[train_rows], labels[train_rows])
            score = f1_score(labels[validation], candidate.predict(matrix[validation]), labels=LABELS,
                             average="macro", zero_division=0)
            tuning.append(dict(max_depth=depth, min_samples_leaf=leaf, validation_macro_f1=score,
                               seconds=perf_counter() - before))
            print(f"depth={depth} leaf={leaf} validation macro-F1={score:.4f}", flush=True)
            if score > best_score:
                best, best_score = candidate, score
    # Fit the rejection operating point on validation only, before inspecting test labels.
    best[-1].n_jobs = 1
    dev_p = best.predict_proba(matrix[validation]).max(axis=1)
    dev_control_p = best.predict_proba(matrix[dev_controls]).max(axis=1)
    threshold = choose_threshold(dev_p)
    manifest_hash = hashlib.sha256((output / "manifest.jsonl").read_bytes()).hexdigest()
    package_versions = {package: version(package) for package in
                        ("numpy", "scipy", "torchsig", "torch", "numba", "scikit-learn", "joblib")}
    artifact = dict(pipeline=best, threshold=threshold, feature_names=FEATURES, labels=LABELS,
                    profile=PROFILE, sample_rate_hz=SAMPLE_RATE, window_samples=WINDOW,
                    feature_schema_version="1.0", training_manifest_sha256=manifest_hash,
                    versions=package_versions)
    model = output / "model.joblib"
    joblib.dump(artifact, model, compress=3)
    loaded = joblib.load(model)
    predicted = loaded["pipeline"].predict(matrix[test])
    confidence = loaded["pipeline"].predict_proba(matrix[test | test_controls]).max(axis=1)
    accepted = confidence >= loaded["threshold"]
    test_indices = np.flatnonzero(test | test_controls)
    predictions = loaded["pipeline"].predict(matrix[test_indices])
    known_accepted = accepted[known[test_indices]]
    np.testing.assert_array_equal(predicted, best.predict(matrix[test]))
    control_scores = {}
    for label in CONTROLS + UNSEEN_CONTROLS:
        mask = labels[test_indices] == label
        control_scores[label] = dict(windows=int(mask.sum()), false_acceptance=float(accepted[mask].mean()),
                                     seen_in_threshold_development=label in CONTROLS)
    nuisance = np.array([[row[key] for key in NUISANCE] for row in rows if row["label"] in LABELS])
    nuisance_split = splits[known]
    nuisance_model = RandomForestClassifier(n_estimators=100, max_depth=12, n_jobs=jobs, random_state=seed)
    nuisance_model.fit(nuisance[nuisance_split == "train"], labels[train_rows])
    inference_ms = []
    for index in np.flatnonzero(test)[:256]:
        before = perf_counter()
        loaded["pipeline"].predict_proba(matrix[index:index + 1])
        inference_ms.append((perf_counter() - before) * 1000)
    with (output / "test_predictions.jsonl").open("x", encoding="utf-8") as stream:
        for index, label, score, accept in zip(test_indices, predictions, confidence, accepted):
            stream.write(json.dumps(dict(row=int(index), label=str(labels[index]), predicted=str(label),
                                         confidence=float(score), accepted=bool(accept))) + "\n")

    split_counts = {}
    for split in ("train", "validation", "test"):
        subset = [row for row in rows if row["split"] == split]
        groups = {(row["label"], row["parent_id"]) for row in subset}
        split_counts[split] = dict(windows=dict(Counter(row["label"] for row in subset)),
                                   parents=dict(Counter(label for label, _ in sorted(groups))))
    high = snrs[test] >= 10
    metrics = dict(profile=PROFILE, labels=LABELS, feature_names=FEATURES, seed=seed, trees=trees,
                   versions=package_versions, python=platform.python_version(), split_counts=split_counts,
                   training_manifest_sha256=manifest_hash, model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                   validation_search=tuning, validation_macro_f1=best_score,
                   selected_parameters=dict(max_depth=best[-1].max_depth, min_samples_leaf=best[-1].min_samples_leaf),
                   test=classification_metrics(labels[test], predicted),
                   test_snr_ge_10=classification_metrics(labels[test][high], predicted[high]),
                   test_per_snr={str(snr): classification_metrics(labels[test][snrs[test] == snr],
                                                                 predicted[snrs[test] == snr]) for snr in SNRS},
                   majority_accuracy=float(np.mean(labels[test] == Counter(labels[train_rows]).most_common(1)[0][0])),
                   nuisance_only_accuracy=nuisance_model.score(nuisance[nuisance_split == "test"], labels[test]),
                   rejection=dict(threshold=threshold, rule="accept if maximum RF probability >= threshold",
                                  validation_known_coverage=float(np.mean(dev_p >= threshold)),
                                  validation_control_false_acceptance=float(np.mean(dev_control_p >= threshold)),
                                  test_known_coverage=float(known_accepted.mean()),
                                  test_known_retained_accuracy=(float(np.mean(predicted[known_accepted] ==
                                                                               labels[test][known_accepted]))
                                                                if known_accepted.any() else None),
                                  test_controls=control_scores),
                   feature_extraction_ms_p50_p95_p99=feature_timing,
                   single_window_inference_ms_p50_p95_p99=np.percentile(inference_ms, [50, 95, 99]).tolist(),
                   model_bytes=model.stat().st_size)
    write_json(output / "metrics.json", metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups-per-class", type=int, default=100)
    parser.add_argument("--control-groups", type=int, default=20)
    parser.add_argument("--crops", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261119)
    parser.add_argument("--trees", type=int, default=200)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.groups_per_class < 10 or min(args.control_groups, args.crops, args.trees, args.jobs) < 1:
        parser.error("Use at least ten parents per class and positive control, crop, tree and job counts")
    if not 0 <= args.seed < 2**32:
        parser.error("Seed must fit in an unsigned 32-bit integer")
    args.output.mkdir(parents=True, exist_ok=False)
    matrix, rows, timing = build_corpus(args.output, args.groups_per_class, args.control_groups, args.crops, args.seed)
    metrics = train(args.output, matrix, rows, args.seed, args.trees, args.jobs, timing)
    print(json.dumps({key: metrics[key] for key in ("validation_macro_f1", "test", "test_snr_ge_10", "rejection")},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
