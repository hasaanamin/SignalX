"""Train and evaluate a long-IQ QPSK retry using actual separated OTA recordings."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from benchmarks.evaluate_ota_modulation import capture_cases, capture_partition, complete_cttc_cases
from benchmarks.replay_ota_scale import sjsu_cases
from benchmarks.train_ota_capture_verifier import migou_cases
from signal_processing.channelization import isolate_band
from signal_processing.classification.ota_channel import (
    WEAK_OBSERVATION_SAMPLES,
    minimum_clock_radial_fourth,
    weak_burst_features,
)

WEAK_RADIAL_FLOOR = 1.80


def development_and_test(data, prior, migou):
    for case in [*capture_cases(data, prior), *migou_cases(migou), *sjsu_cases(data)]:
        partition = capture_partition(case)
        if case["source"] == "CTTC":
            if case["nominal_snr_db"] == 0 and case["group"] == "f708_0":
                # Keep file 2 entirely reserved. File 1 supplies disjoint time intervals for development.
                boundary = case["start"] + 14 * WEAK_OBSERVATION_SAMPLES
                yield dict(case, stop=boundary, split="train")
                yield dict(case, start=boundary, split="validation")
                continue
            if case["group"] == "f2450_0" and case["expected"] == "qpsk":
                continue
        yield dict(case, split=partition)
    yield from (dict(case, split="test") for case in complete_cttc_cases(data))
    yield from weak_test_cases(data)


def weak_test_cases(data):
    for name in ("qpsk", "gaussian"):
        filename = data / f"cttc_f708_{name}_file_2.cf32"
        iq = np.memmap(filename, dtype="<c8", mode="r")
        start, stop = 14_800_000, 21_400_000
        noise = np.mean(np.abs(iq[500_000:1_500_000])**2)
        active = np.mean(np.abs(iq[start:stop])**2)
        snr = float(10 * np.log10((active - noise) / noise))
        with filename.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        yield dict(capture=filename.stem, source="CTTC", split="test", sample_rate=2_000_000,
                   expected=name if name == "qpsk" else None, measured_full_band_snr_db=snr,
                   iq=iq, start=start, stop=stop, sha256=digest)


def observations(case, limit):
    size = WEAK_OBSERVATION_SAMPLES
    iq, start, stop = case["iq"], case["start"], case["stop"]
    count = max(0, (stop - start) // size)
    for index in start + size * np.linspace(0, count - 1, min(limit, count), dtype=int):
        yield iq[index:index + size]


def spectrum_observations(case, limit):
    rate = case["sample_rate"]
    size = WEAK_OBSERVATION_SAMPLES
    # This is the same output rate and channel filter as a 750 kHz Spectrum selection.
    padding = rate // 1000
    count = (case["stop"] - case["start"] - 2 * padding) // size
    for pos in case["start"] + size * np.linspace(0, count - 1, min(limit, max(0, count)), dtype=int):
        region = case["iq"][pos:pos + size + 2 * padding]
        filtered, leading = isolate_band(region, rate, -375_000, 375_000, rate)
        skip = max(0, padding - leading)
        if len(filtered) >= skip + size:
            yield filtered[skip:skip + size]


def measure_case(case, limit):
    rows = []
    paths = {"iq": observations(case, limit)}
    if case["source"] == "CTTC":
        paths["spectrum"] = spectrum_observations(case, limit)
    for path, iterator in paths.items():
        bursts = list(iterator)
        if not bursts:
            continue
        feature_sets = {key: np.stack([weak_burst_features(burst, filtered=filtered) for burst in bursts])
                        for key, filtered in (("raw", False), ("filtered", True))}
        metadata = {key: value for key, value in case.items() if key != "iq"}
        rows.append(dict(metadata, path=path, features=feature_sets))
    print(case["split"], case["capture"], flush=True)
    return rows


def select_model(measurements, features, *, weak_only):
    train = [row for row in measurements if row["split"] == "train"]
    validation = [row for row in measurements if row["split"] == "validation"]
    x = np.concatenate([row["features"][features] for row in train])
    y = np.repeat([row["expected"] == "qpsk" for row in train], [len(row["features"][features]) for row in train])
    estimators = [make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced"))
                  for c in (.02, .15, 1.)]
    estimators += [ExtraTreesClassifier(n_estimators=192, min_samples_leaf=leaf, class_weight="balanced",
                                        random_state=19073) for leaf in (2, 4, 8)]
    if weak_only:
        eligible = minimum_clock_radial_fourth(x) >= WEAK_RADIAL_FLOOR
        x, y = x[eligible], y[eligible]
        # Timing-conditioned moments and phase lines do not depend on absolute frequency.
        clock_columns = list(range(x.shape[1] - 22, x.shape[1]))
        estimators += [make_pipeline(ColumnTransformer([("clock", "passthrough", clock_columns)]),
                                     StandardScaler(), LogisticRegression(C=c, class_weight="balanced"))
                       for c in (.02, .15, 1.)]
    best = None
    for model in estimators:
        model.fit(x, y)
        scores = []
        for row in validation:
            matrix = row["features"][features]
            probabilities = model.predict_proba(matrix)[:, 1]
            if weak_only:
                probabilities[minimum_clock_radial_fourth(matrix) < WEAK_RADIAL_FLOOR] = 0
            scores.append((row, probabilities))
        negatives = np.concatenate([p for row, p in scores if row["expected"] != "qpsk"])
        cutoff = max(.70, float(negatives.max()) + .025)
        if cutoff > 1.:
            continue
        weak = [float((p >= cutoff).mean()) for row, p in scores
                if row["expected"] == "qpsk" and row.get("measured_full_band_snr_db") is not None
                and row["measured_full_band_snr_db"] < 0]
        positive = [float((p >= cutoff).mean()) for row, p in scores if row["expected"] == "qpsk"]
        if weak_only:
            margin = min(float(np.quantile(p, .10)) for row, p in scores
                         if row["expected"] == "qpsk" and row.get("measured_full_band_snr_db") is not None
                         and row["measured_full_band_snr_db"] < 0) - cutoff
            quality = (min(weak), np.mean(weak), margin)
        else:
            quality = (np.mean(weak), np.mean(positive), cutoff)
        if best is None or quality > best[0]:
            best = (quality, model, cutoff)
    if best is None:
        raise ValueError("No estimator could meet the validation rejection policy")
    return best[1:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "prior", "migou", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--windows", type=int, default=12)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--reuse-features", action="store_true", help="Reuse features from the exact same capture split")
    parser.add_argument("--weak-only", action="store_true", help="Fit the retry only within its weak-signal gate")
    args = parser.parse_args()
    if args.windows < 1 or args.jobs < 1:
        parser.error("Use at least one observation per capture and one feature worker")
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output / "features.joblib"
    with threadpool_limits(1):
        if args.reuse_features:
            rows = joblib.load(cache)
        else:
            cases = development_and_test(args.data, args.prior, args.migou)
            with ThreadPoolExecutor(max_workers=args.jobs) as executor:
                groups = executor.map(partial(measure_case, limit=args.windows), cases)
                rows = [row for group in groups for row in group]
            joblib.dump(rows, cache, compress=3)
        accepted = {}
        for features in ("raw", "filtered"):
            model, cutoff = select_model(rows, features, weak_only=args.weak_only)
            results = []
            for row in rows:
                matrix = row["features"][features]
                scores = model.predict_proba(matrix)[:, 1]
                weak = ((minimum_clock_radial_fourth(matrix) >= WEAK_RADIAL_FLOOR)
                        & (minimum_clock_radial_fourth(row["features"]["raw"]) >= WEAK_RADIAL_FLOOR))
                case = {key: value for key, value in row.items() if key != "features"}
                results.append(dict(case, windows=len(scores), matched_qpsk=int((scores >= cutoff).sum()),
                                    weak_matches=int(((scores >= cutoff) & weak).sum()),
                                    score_min=float(scores.min()), score_max=float(scores.max())))
            report = dict(cutoff=cutoff, radial_floor=WEAK_RADIAL_FLOOR, conditioned=args.weak_only, results=results)
            accepted[features] = report
            joblib.dump(dict(model=model, threshold=cutoff, filtered=features == "filtered",
                             radial_floor=WEAK_RADIAL_FLOOR),
                        args.output / f"{features}.joblib", compress=3)
            for row in results:
                if row["split"] == "test" and row["source"] == "CTTC":
                    print(features, row["capture"], row["path"], row["matched_qpsk"], row["windows"], flush=True)
    (args.output / "long_ablation.json").write_text(json.dumps(accepted, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
