"""Train and score OTA modulation checkpoints from publisher splits and optional synthetic IQ."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import h5py
import joblib
import numpy as np
from scipy.signal import resample_poly
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from signal_processing.classification.ota_features import FRAME_SIZES, PROFILE, frame_features
from signal_processing.classification.waveform_features import LABELS, WINDOW

SPLITS = ("train", "val", "test")
SNR_AUGMENTATION = (-6, 0, 6, 12)
INDOOR_ROW_STARTS = {"train": (0, 24576, 49152, 73728, 98304),
                     "val": (32768, 245760, 507904), "test": (32768, 245760, 507904)}
LABEL_MAP = {"QAM16": "16qam", "QAM64": "64qam", "QAM256": "256qam", "PSK8": "8psk",
             "APSK16": "16apsk", "2-FSK": "2fsk", "ofdm-64": "ofdm", "ofdm-128": "ofdm"}


@dataclass
class Rows:
    x: np.ndarray
    label: np.ndarray
    snr: np.ndarray
    source: np.ndarray

    @classmethod
    def merge(cls, batches):
        return cls(*(np.concatenate([getattr(batch, key) for batch in batches])
                     for key in ("x", "label", "snr", "source")))


def labels(values):
    return np.array([LABEL_MAP.get(str(value), str(value).lower()) for value in values])


def selected_indices(strata, limit, rng):
    selected = []
    for mask in np.unique(strata, axis=0):
        indices = np.flatnonzero(np.all(strata == mask, axis=1))
        selected.extend(rng.choice(indices, min(limit, len(indices)), replace=False))
    return np.sort(selected)


def frames(iq, size, label, snr, rng, *, augment=False, variation=False):
    iq = np.asarray(iq, dtype=np.complex64)
    wide = None
    if variation:
        # Change samples per symbol before taking the training crop. Filtering
        # before decimation avoids folded noise and modulation components.
        ratio = int(rng.choice((2, 3, 4)))
        wide = resample_poly(iq, 1, ratio, axis=1)
        start = rng.integers(0, wide.shape[1] - size + 1, size=(len(wide), 1))
        wide = np.take_along_axis(wide, start + np.arange(size), axis=1)
    if iq.shape[1] > size:
        start = rng.integers(0, iq.shape[1] - size + 1, size=(len(iq), 1))
        iq = np.take_along_axis(iq, start + np.arange(size), axis=1)
    outputs = [(iq, snr, False)]
    if augment:
        power = np.mean(np.abs(iq - iq.mean(axis=1, keepdims=True))**2, axis=1)
        powers = 10. ** (snr.astype(float) / 10)
        signal = power * powers / (1 + powers)
        for target in SNR_AUGMENTATION:
            extra_noise = np.maximum(signal * 10 ** (-target / 10) - (power - signal), 0)
            noise = rng.standard_normal((2, *iq.shape), dtype=np.float32)
            mixed = iq + (noise[0] + 1j * noise[1]) * np.sqrt(.5 * extra_noise[:, None])
            outputs.append((mixed, np.full(len(iq), target), True))
    if wide is not None:
        n = iq.shape[1]
        offset = rng.uniform(-.3, .3, (len(iq), 1))
        rotation = np.exp(2j * np.pi * (offset * np.arange(n) + rng.random((len(iq), 1))))
        outputs.append((wide * rotation, snr, True))
    for values, levels, modified in outputs:
        valid = np.isfinite(values).all(axis=1) & (np.abs(values).max(axis=1) > 0)
        yield frame_features(values[valid]), label[valid], levels[valid], modified


def _ota_batches(data, split, name, cap, rng):
    if name == "indoor":
        raw = data[f"{split}_data"]
        ids, levels = data[f"{split}_labels"].asstr(), data[f"{split}_snrs"]
        regions = (slice(0, len(raw)),)
        if len(raw) > 100_000:
            regions = tuple(slice(start, start + 8192) for start in INDOOR_ROW_STARTS[split])
        positions = np.concatenate([np.arange(region.start, region.stop) for region in regions])
        modulation = labels(np.concatenate([ids[region] for region in regions]))
        snr = np.concatenate([levels[region].ravel() for region in regions])
        indices = selected_indices(np.column_stack((modulation, snr)), cap, rng)
    else:
        raw = data["X"]
        lookup = {value: key for key, value in json.loads(data.attrs["mod2id_json"]).items()}
        modulation = labels([lookup[i] for i in data["y_mod"][:]])
        snr = data["y_snr"][:]
        indices = selected_indices(np.column_stack((modulation, snr, data["y_chan"][:])), cap, rng)
        positions = np.arange(len(raw))
    for at in range(0, len(indices), 128):
        batch = indices[at:at + 128]
        items = raw[positions[batch]].reshape(len(batch), -1, 2).astype(np.float32)
        yield items[..., 0] + 1j * items[..., 1], modulation[batch], snr[batch]


def _record_batches(path, split, cap, rng):
    with (path / "manifest.jsonl").open(encoding="utf-8") as file:
        manifest = [json.loads(line) for line in file]
    parent_splits = {(row["split"], row["parent"]) for row in manifest}
    if len(parent_splits) != len({parent for _, parent in parent_splits}):
        raise ValueError("A synthetic parent crosses partitions")
    iq = np.memmap(path / "iq.cf32", dtype="<c8", mode="r").reshape(-1, WINDOW)
    if len(iq) != len(manifest):
        raise ValueError("IQ and manifest have different row counts")
    rows = [row for row in manifest if row["split"] == {"val": "validation"}.get(split, split)]
    modulation = labels([row["label"] for row in rows])
    snr = np.array([-99 if row["snr_db"] is None else row["snr_db"] for row in rows])
    indices = selected_indices(np.column_stack((modulation, snr)), cap, rng)
    for at in range(0, len(indices), 128):
        batch = indices[at:at + 128]
        yield iq[[rows[i]["index"] for i in batch]], modulation[batch], snr[batch]


def build_features(path, split, name, size, cap, output, rng):
    identity = path / "manifest.jsonl" if name == "synth" else path
    inputs = (identity, path / "iq.cf32") if name == "synth" else (identity,)
    input_stats = [(str(item.resolve()), item.stat().st_mtime_ns, item.stat().st_size) for item in inputs]
    key = json.dumps((PROFILE, input_stats, rng.bit_generator.state), sort_keys=True)
    cache_id = hashlib.sha256(key.encode()).hexdigest()[:12]
    cache = output / f"features_{name}_{split}_{size}_{cap}_{cache_id}.npz"
    if cache.exists():
        with np.load(cache) as saved:
            return Rows(*(saved[key] for key in ("x", "label", "snr", "source")))
    if name == "synth":
        batches = _record_batches(path, split, cap, rng)
    else:
        h5 = h5py.File(path, "r", rdcc_nbytes=48 * 1024**2)
        batches = _ota_batches(h5, split, name, cap, rng)
    extracted = []
    try:
        for iq, modulation, snr in batches:
            for x, y, level, modified in frames(iq, size, modulation, snr, rng,
                                                augment=name == "multipath",
                                                variation=name == "synth" and split == "train"):
                source = f"{name}_augmented" if modified else name
                extracted.append(Rows(x, y, level, np.full(len(y), source)))
    finally:
        if name != "synth":
            h5.close()
    result = Rows.merge(extracted)
    np.savez(cache, **vars(result))
    print(f"{size} samples | {split:5} {name:10} | {len(result.label):6} feature rows", flush=True)
    return result


def _scores(model, rows, thresholds):
    probabilities = model.predict_proba(rows.x)
    index = probabilities.argmax(axis=1)
    best = model.classes_[index]
    confidence = probabilities[np.arange(len(best)), index]
    accepted = confidence >= np.array([thresholds.get(label, np.inf) for label in best])
    return best, confidence, accepted


def _evaluate(model, rows, thresholds):
    best, _, accepted = _scores(model, rows, thresholds)
    truth = rows.label
    correct = best == truth
    eligible = np.isin(truth, LABELS)
    # An unqualified QAM family label establishes neither an order hit nor a
    # false accept. Keep it out of both order-specific denominators.
    ambiguous = truth == "qam"
    family_hit = ambiguous & np.isin(best, ("16qam", "64qam", "256qam"))
    groups = {}
    for source in np.unique(rows.source):
        source_rows = rows.source == source
        groups[source] = {}
        levels = [("all", source_rows), ("ge_0", source_rows & (rows.snr >= 0)),
                  ("ge_minus_6", source_rows & (rows.snr >= -6))]
        levels += [(f"{snr:g}", source_rows & (rows.snr == snr))
                   for snr in np.unique(rows.snr[source_rows])]
        for level, scope in levels:
            known = scope & eligible
            other = scope & ~eligible & ~ambiguous
            known_count = int(known.sum())
            correct_count = int((correct & known).sum())
            accepted_count = int((correct & accepted & known).sum())
            groups[source][level] = dict(
                windows=int(scope.sum()), eligible=known_count, correct=correct_count,
                accepted_correct=accepted_count,
                top1_accuracy=correct_count / known_count if known_count else None,
                accepted_accuracy=accepted_count / known_count if known_count else None,
                qam_family_windows=int((scope & ambiguous).sum()),
                qam_family_correct=int((scope & family_hit).sum()),
                false_accepts=int((accepted & other).sum()),
                controls=int(other.sum()),
                confusion={label: dict(Counter(best[scope & (truth == label)]))
                           for label in np.unique(truth[scope])},
                accepted_confusion={label: dict(Counter(best[scope & accepted & (truth == label)]))
                                    for label in np.unique(truth[scope])},
            )
    return groups


def _validation_thresholds(model, validation):
    best, confidence, _ = _scores(model, validation, {})
    thresholds = {}
    for label in LABELS:
        predicted = (best == label) & (validation.snr >= -6) & (validation.label != "qam")
        eligible = validation.label == label
        for cutoff in np.r_[.35, np.arange(.4, 1., .025), 1.]:
            issued = predicted & (confidence >= cutoff)
            count = issued.sum()
            if count >= 20 and np.mean(eligible[issued]) >= .90:
                thresholds[label] = float(cutoff)
                break
    return thresholds


def _fit(kind, train, jobs, seed):
    use = train.label != "qam"
    counts = Counter(zip(train.source[use], train.label[use]))
    weights = np.array([1 / np.sqrt(counts[source, label])
                        for source, label in zip(train.source[use], train.label[use])])
    if kind == "extra":
        model = ExtraTreesClassifier(n_estimators=190, max_features=.45, n_jobs=jobs,
                                     min_samples_leaf=3, max_depth=23, random_state=seed)
    else:
        model = HistGradientBoostingClassifier(max_iter=135, max_leaf_nodes=23, l2_regularization=2,
                                               max_features=.7, early_stopping=False,
                                               random_state=seed)
    model.fit(train.x[use], train.label[use], sample_weight=weights / weights.mean())
    if kind == "extra":
        model.n_jobs = 1
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--indoor", type=Path)
    parser.add_argument("--multipath", type=Path)
    parser.add_argument("--synth", type=Path)
    parser.add_argument("--size", type=int, nargs="+", choices=FRAME_SIZES, default=FRAME_SIZES)
    parser.add_argument("--cap", type=int, default=100)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=38227)
    parser.add_argument("--kind", choices=("extra", "hist"), default="extra")
    args = parser.parse_args()
    if not any((args.indoor, args.multipath, args.synth)) or args.cap < 1 or args.jobs < 1:
        parser.error("Provide at least one corpus, a positive cap, and a positive thread count")
    args.output.mkdir(exist_ok=True, parents=True)
    models, metrics = {}, {}
    with threadpool_limits(args.jobs, user_api="openmp"), threadpool_limits(1, user_api="blas"):
        for size in args.size:
            profiles = {}
            for index, split in enumerate(SPLITS):
                batches = []
                seed = [args.seed, size, index]
                if args.multipath:
                    batches.append(build_features(args.multipath / f"subset_{split}.h5", split,
                                                   "multipath", size, args.cap, args.output,
                                                   np.random.default_rng(seed)))
                if args.indoor and size == 128:
                    batches.append(build_features(args.indoor, split, "indoor", size,
                                                   args.cap, args.output, np.random.default_rng(seed)))
                if args.synth:
                    batches.append(build_features(args.synth, split, "synth", size,
                                                   args.cap, args.output, np.random.default_rng(seed + [2])))
                profiles[split] = Rows.merge(batches)
            print(f"Fitting {args.kind} on {len(profiles['train'].label)} {size}-sample observations", flush=True)
            model = _fit(args.kind, profiles["train"], args.jobs, args.seed)
            thresholds = _validation_thresholds(model, profiles["val"])
            models[size] = dict(model=model, thresholds=thresholds)
            metrics[size] = {split: _evaluate(model, profiles[split], thresholds)
                             for split in ("val", "test")}
            for source, cohort in metrics[size]["test"].items():
                result = cohort["ge_0"]
                print(size, source, "+0 dB", result["correct"], "/", result["eligible"],
                      "accepted", result["accepted_correct"], flush=True)
    artifact = dict(profile=PROFILE, sklearn_version=version("scikit-learn"), models=models,
                    qualified_labels=(), training_seed=args.seed)
    checkpoint = args.output / f"{args.kind}_model.joblib"
    joblib.dump(artifact, checkpoint, compress=3)
    with checkpoint.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    report = dict(profile=PROFILE, checkpoint_sha256=digest, datasets={
        key: str(getattr(args, key)) for key in ("indoor", "multipath", "synth") if getattr(args, key)
    }, indoor_row_starts=INDOOR_ROW_STARTS, snr_augmentation=SNR_AUGMENTATION,
        cap=args.cap, metrics=metrics)
    (args.output / f"{args.kind}_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
