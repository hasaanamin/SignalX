"""Train and qualify the SignalX standalone waveform decision model."""

import argparse
import hashlib
import json
import math
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.signal import resample_poly, upfirdn

from generate_torchsig_detector_dataset import build_waveform, import_torchsig_builders, write_json
from signal_processing.classification.waveform_features import (
    LABELS,
    PROFILE,
    SAMPLE_RATE,
    WINDOW,
    extract,
)

SNRS = (-5, 0, 5, 10, 15, 20, 25)
POSITIVE_SNRS = (-5, 0, .5, 1, 2, 3, 5, 10, 15, 20, 25)
CONTROLS = ("noise", "tone", "ofdm-64", "4gfsk", "2msk", "am", "mixed")
UNSEEN = ("256qam", "ofdm-128", "4fsk")
ORDERS = {"bpsk": 2, "qpsk": 4, "8psk": 8, "16qam": 16, "64qam": 64, "256qam": 256}
_TIME = np.arange(WINDOW)


def reference_waveform(kind, count, bandwidth, rng):
    """An independent RRC/CPM implementation to vary generator provenance."""
    order = ORDERS.get(kind)
    h = .5 if kind in ("gmsk", "2msk") else rng.uniform(.7, 1.)
    nominal_rate = bandwidth / (1 if order else (1.0 if kind == "gmsk" else h + .7))
    sps = int(round(SAMPLE_RATE / nominal_rate))
    symbols = rng.integers(order or 2, size=math.ceil(count * nominal_rate / SAMPLE_RATE) + 30)
    if order:
        if kind.endswith("qam"):
            side = int(np.sqrt(order))
            symbols = 2 * (symbols % side) - side + 1 + 1j * (2 * (symbols // side) - side + 1)
        else:
            symbols = np.exp(2j * np.pi * symbols / order)
        beta = rng.uniform(.18, .55)
        # Sample the RRC impulse response including its removable singularities.
        t = np.arange(-7 * sps, 7 * sps + 1) / sps
        denom = np.pi * t * (1 - (4 * beta * t)**2)
        taps = np.zeros_like(t)
        valid = np.abs(denom) > 1e-10
        taps[valid] = (np.sin(np.pi * t[valid] * (1 - beta))
                       + 4 * beta * t[valid] * np.cos(np.pi * t[valid] * (1 + beta))) / denom[valid]
        taps[t == 0] = 1 + beta * (4 / np.pi - 1)
        singular = ~valid & (t != 0)
        taps[singular] = beta / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta))
                                             + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
        z = upfirdn(taps, symbols, up=sps)
    else:
        frequency = np.repeat(2 * symbols - 1, sps).astype(float)
        if kind == "gmsk":
            t = np.arange(-4 * sps, 4 * sps + 1) / sps
            gaussian = np.exp(-2 * (np.pi * rng.uniform(.18, .43) * t)**2 / np.log(2))
            frequency = np.convolve(frequency, gaussian / gaussian.sum(), mode="same")
        z = np.exp(1j * np.pi * h / sps * np.cumsum(frequency))
    # Vary the clock continuously instead of tying the reference rate to integer sps.
    factor = int(round(256 * (SAMPLE_RATE / sps) / nominal_rate))
    z = resample_poly(z, factor, 256)
    if len(z) < count + 16:
        raise ValueError("Reference waveform has insufficient guard samples")
    start = (len(z) - count) // 2
    return z[start:start + count]


def waveform(kind, source, count, bandwidth, seed, builders):
    rng = np.random.default_rng(seed)
    if kind == "tone":
        return np.exp(2j * np.pi * rng.uniform(-.11, .11) * np.arange(count))
    if kind == "am":
        t = np.arange(count) / SAMPLE_RATE
        audio = sum(rng.uniform(.05, .20) * np.sin(2 * np.pi * rng.uniform(300, 18_000) * t)
                    for _ in range(6))
        return (1 + audio) * np.exp(2j * np.pi * rng.uniform(-45_000, 45_000) * t)
    if kind == "mixed":
        first = reference_waveform("qpsk", count, bandwidth, rng)
        second = reference_waveform("16qam", count, bandwidth, rng)
        first /= np.sqrt(np.mean(np.abs(first)**2))
        second /= np.sqrt(np.mean(np.abs(second)**2))
        offset = rng.choice((-1, 1)) * rng.uniform(.025, .11)
        return first + rng.uniform(.55, .95) * second * np.exp(2j * np.pi * offset * np.arange(count))
    if source == "reference":
        return reference_waveform(kind, count, bandwidth, rng)
    if kind in ("gmsk", "2msk"):
        generator = builders["fsk"](seed=seed, sample_rate=SAMPLE_RATE, bandwidth_min=bandwidth,
                                    bandwidth_max=bandwidth, fsk_type=kind.lstrip("2"),
                                    constellation_size=2, signal_duration_in_samples_min=count,
                                    signal_duration_in_samples_max=count)
        generator.validate_metadata_fields()
        data = np.asarray(generator().data)
    else:
        data, _ = build_waveform(kind, count, bandwidth, SAMPLE_RATE, seed, builders)
    return data


def channel(parent, offset, rng):
    points = offset + rng.uniform(0, 1) + _TIME * (1 + rng.uniform(-45, 45) * 1e-6)
    indices = np.arange(len(parent))
    data = np.interp(points, indices, parent)
    if rng.random() < .60:
        tap = rng.uniform(.05, .34) * np.exp(1j * rng.uniform(-np.pi, np.pi))
        data += tap * np.interp(points - rng.uniform(1, 5), indices, parent)
    data *= np.exp(1j * (rng.uniform(-np.pi, np.pi) + 2 * np.pi * rng.uniform(-22_000, 22_000)
                        * _TIME / SAMPLE_RATE))
    return data / np.sqrt(np.mean(np.abs(data)**2))


def _extract_windows(samples, retry, matched_symbols):
    return [extract(iq, constellation=retry, matched_symbols=matched_symbols) for iq in samples]


def generate(output, parents, controls, seed, retry, *, test_only=False, positive_snr=False,
             matched_symbols=False, feature_workers=1, keep_iq=True):
    builders = import_torchsig_builders()
    if retry:
        # Near-family examples inform rejection. Held-out groups use fresh
        # seeds and different challenge families from this round's training.
        train_controls = CONTROLS + ("256qam", "4fsk")
        test_controls = train_controls + ("ofdm-128",)
    else:
        train_controls = CONTROLS
        test_controls = CONTROLS + UNSEEN
    schedule = []
    for split, count in (("train", parents), ("validation", parents // 4), ("test", parents // 4)):
        if test_only and split != "test":
            continue
        outliers = test_controls if split == "test" else train_controls
        for label in LABELS + outliers:
            for parent in range(count if label in LABELS else controls):
                schedule.append((split, label, parent))
    rows, features, basic_width = [], [], None
    iq_path = output / "iq.cf32"
    with ExitStack() as stack:
        manifest = stack.enter_context((output / "manifest.jsonl").open("x", encoding="utf-8", newline="\n"))
        iq_file = stack.enter_context(iq_path.open("xb")) if keep_iq else None
        pool = stack.enter_context(ProcessPoolExecutor(feature_workers)) if feature_workers > 1 else None
        pending = deque()
        for index, (split, label, parent_index) in enumerate(schedule):
            key = f"{split}/{label}/{parent_index}"
            digest = hashlib.sha256(f"{seed}/{key}".encode()).digest()
            waveform_seed = int.from_bytes(digest[:4], "little")
            rng = np.random.default_rng(int.from_bytes(digest[4:12], "little"))
            ref_capable = label in ORDERS or label in ("gmsk", "2fsk", "2msk")
            source = "reference" if ref_capable and parent_index % 2 else "torchsig"
            if label in ("tone", "noise", "am", "mixed"):
                source = "analytic"
            bandwidth = int(rng.integers(80_000, 180_001))
            parent = None if label == "noise" else waveform(label, source, WINDOW + 512,
                                                          bandwidth, waveform_seed, builders)
            if parent is not None:
                if parent.shape != (WINDOW + 512,) or not np.isfinite(parent).all():
                    raise ValueError(f"Invalid generated parent {key}")
                clean = channel(parent, 224, rng)
                parent_hash = hashlib.sha256(parent.astype("<c8").tobytes()).hexdigest()
            else:
                clean, parent_hash = None, None
            if label in LABELS:
                levels = POSITIVE_SNRS if positive_snr else SNRS
            elif label == "noise":
                levels = (None,)
            else:
                levels = (0, 1, 3, 5, 10, 20, 25) if positive_snr else (0, 10, 20, 25)
            samples = []
            for snr in levels:
                noise = rng.standard_normal(WINDOW) + 1j * rng.standard_normal(WINDOW)
                if label == "noise" and parent_index % 2:
                    noise[1:] += rng.uniform(.3, .85) * noise[:-1].copy()
                noise /= np.sqrt(np.mean(np.abs(noise)**2))
                data = noise if clean is None else clean + noise * 10**(-snr / 20)
                data = (data * rng.uniform(.04, .20)).astype("<c8")
                if iq_file is not None:
                    data.tofile(iq_file)
                if basic_width is None:
                    basic_width = len(extract(data, timing=False))
                samples.append(data)
                row = dict(index=len(rows), split=split, label=label, parent=key, seed=waveform_seed,
                           parent_sha256=parent_hash, source=source, bandwidth_hz=bandwidth, snr_db=snr)
                rows.append(row)
                manifest.write(json.dumps(row) + "\n")
            if pool is None:
                features.extend(_extract_windows(samples, retry, matched_symbols))
            else:
                pending.append(pool.submit(_extract_windows, samples, retry, matched_symbols))
                if len(pending) >= 2 * feature_workers:
                    features.extend(pending.popleft().result())
            if (index + 1) % 100 == 0:
                print(f"Generated and analyzed {index + 1}/{len(schedule)} parents", flush=True)
        for future in pending:
            features.extend(future.result())
    for field in ("seed", "parent_sha256"):
        unique = [next(row[field] for row in group) for group in _parents(rows).values()]
        non_null = [value for value in unique if value is not None]
        if len(non_null) != len(set(non_null)):
            raise ValueError(f"Duplicate parent {field}")
    matrix = np.asarray(features)
    np.savez_compressed(output / "features.npz", features=matrix, basic_width=basic_width,
                        constellation=retry, matched_symbols=matched_symbols)
    return rows, matrix, basic_width


def _parents(rows):
    parents = defaultdict(list)
    for row in rows:
        parents[row["parent"]].append(row)
    return parents


def decisions(model, data, thresholds):
    scores = model.predict_proba(data)
    winner = scores.argmax(axis=1)
    labels = model.classes_[winner]
    labels = np.where(np.isin(labels, LABELS), labels, "other")
    confidence = scores[np.arange(len(winner)), winner]
    accept = np.array([label in thresholds and confidence[i] >= thresholds[label]
                       for i, label in enumerate(labels)])
    return labels, confidence, accept


def thresholds_for(truth, high, labels, confidence):
    """Thresholds calibrated on predicted classes, including controls and low SNR."""
    thresholds = {}
    for label in LABELS:
        mask = labels == label
        score = confidence[mask]
        correct = truth[mask] == label
        useful = correct & high[mask]
        for cutoff in np.unique(score):
            accepted = score >= cutoff
            if accepted.sum() >= 25 and correct[accepted].mean() >= .965 and np.count_nonzero(useful & accepted) >= 20:
                thresholds[label] = float(cutoff)
                break
    return thresholds


def evaluate(rows, labels, confidence, accepted, *, adjacent_gate=False, positive_snr=False):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    truth = np.array([row["label"] for row in rows])
    snr = np.array([np.nan if row["snr_db"] is None else row["snr_db"] for row in rows])
    known = np.isin(truth, LABELS)
    high = known & ((snr > 0) if positive_snr else (snr >= 10))
    by_class = {}
    for label in LABELS:
        is_label = high & (truth == label)
        selected = (high | ~known) & accepted & (labels == label)
        by_class[label] = dict(precision=float(np.mean(truth[selected] == label)) if selected.any() else 0.,
                               coverage=float(accepted[is_label].mean()),
                               correct_route_rate=float(np.mean(accepted[is_label] & (labels[is_label] == label))),
                               accepted_predictions=int(selected.sum()), high_snr_windows=int(is_label.sum()))
    controls = {label: dict(windows=int((truth == label).sum()),
                            false_acceptance=float(accepted[truth == label].mean()))
                for label in sorted(set(truth[~known]))}
    false_acceptance = float(accepted[~known].mean())
    per_snr = {}
    for level in POSITIVE_SNRS if positive_snr else SNRS:
        mask = known & (snr == level)
        if not mask.any():
            continue
        selected = mask & accepted
        correct = labels == truth
        per_snr[str(level)] = dict(
            accuracy=accuracy_score(truth[mask], labels[mask]), coverage=float(accepted[mask].mean()),
            precision=float(correct[selected].mean()) if selected.any() else 0.,
            correct_route_rate=float((accepted[mask] & correct[mask]).mean()),
            by_class={label: dict(windows=int(group.sum()), correct=int((group & correct & accepted).sum()),
                                  accepted=int((group & accepted).sum()),
                                  predictions=int((selected & (labels == label)).sum()))
                      for label in LABELS if (group := (mask & (truth == label))).any()})
    boundary_passed = not positive_snr or all(
        all(item["correct"] >= .70 * item["windows"]
            and item["correct"] >= .95 * item["predictions"] for item in stats["by_class"].values())
        for level, stats in per_snr.items() if float(level) > 0)
    adjacent_passed = all(controls[label]["false_acceptance"] <= .10 for label in ("256qam", "4fsk")
                          if label in controls)
    return dict(windows=len(rows), closed_accuracy=accuracy_score(truth[known], labels[known]),
                closed_macro_f1=f1_score(truth[known], labels[known], labels=LABELS, average="macro", zero_division=0),
                high_snr_accuracy=accuracy_score(truth[high], labels[high]),
                high_snr_coverage=float(accepted[high].mean()),
                high_snr_precision=float(np.mean(truth[high & accepted] == labels[high & accepted]))
                if (high & accepted).any() else 0., high_snr_by_class=by_class,
                high_snr_confusion_labels=[*LABELS, "other"],
                high_snr_confusion=confusion_matrix(truth[high], labels[high], labels=(*LABELS, "other")).tolist(),
                per_snr=per_snr, positive_snr=positive_snr, boundary_passed=boundary_passed,
                controls=controls, control_false_acceptance=false_acceptance,
                adjacent_gate=adjacent_gate, adjacent_passed=adjacent_passed,
                passed=(boundary_passed and false_acceptance <= .05 and (adjacent_passed or not adjacent_gate)
                        and all(v["precision"] >= .95 and v["coverage"] >= .70 for v in by_class.values())))


def fit(output, rows, features, basic_width, seed, jobs, retry, *, positive_snr=False,
        matched_symbols=False):
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits

    split = np.array([row["split"] for row in rows])
    train, val, test = [split == name for name in ("train", "validation", "test")]
    truth = np.array([row["label"] for row in rows])
    snr = np.array([np.nan if row["snr_db"] is None else row["snr_db"] for row in rows])
    high = (snr > 0) if positive_snr else (snr >= 10)
    target = np.where(np.isin(truth, LABELS), truth, "other")
    if retry:
        target = np.where(truth == "256qam", "other_qam", target)
        target = np.where(truth == "4fsk", "other_fsk", target)
    # Keep lower-SNR examples while emphasizing the operating band that is
    # supposed to hand off to a demodulator. Balance the broad other category.
    weights = np.where(high, 1.5, 1.)
    if positive_snr:
        weights[(snr > 0) & (snr <= 5)] = 2.5
    fit_labels = np.unique(target[train])
    for label in fit_labels:
        mask = train & (target == label)
        weights[mask] /= weights[mask].sum() / train.sum() * len(fit_labels)
    candidates = []
    dev_rows = [row for row in rows if row["split"] == "validation"]
    test_rows = [row for row in rows if row["split"] == "test"]
    current_best = None
    with threadpool_limits(limits=jobs):
        # The extra constellation features occupy the last 24 columns.
        timed_width = features.shape[1] - (24 if retry else 0)
        variants = [(False, False, basic_width), (True, False, timed_width)]
        if retry:
            variants.append((True, True, features.shape[1]))
        if matched_symbols:
            variants = [(True, retry, features.shape[1])]
        for timing, constellation, width in variants:
            for leaves in (15, 31):
                model = HistGradientBoostingClassifier(max_iter=160, max_leaf_nodes=leaves,
                                                      min_samples_leaf=22, learning_rate=.10,
                                                      l2_regularization=.5, early_stopping=False,
                                                      random_state=seed)
                started = perf_counter()
                model.fit(features[train, :width], target[train], sample_weight=weights[train])
                label, confidence, _ = decisions(model, features[val, :width], {})
                thresholds = thresholds_for(truth[val], high[val], label, confidence)
                label, confidence, accepted = decisions(model, features[val, :width], thresholds)
                score = evaluate(dev_rows, label, confidence, accepted, adjacent_gate=retry,
                                 positive_snr=positive_snr)
                per_class = score["high_snr_by_class"].values()
                # Prefer safety first, then usable per-class coverage. Penalize
                # a candidate that declines an entire supported modulation.
                coverage = np.array([item["correct_route_rate"] for item in per_class])
                if positive_snr:
                    coverage = np.array([item["correct"] / item["windows"]
                                         for level, stats in score["per_snr"].items() if 0 < float(level) <= 5
                                         for item in stats["by_class"].values()])
                excess = max(0., score["control_false_acceptance"] - .05)
                if retry:
                    excess += max(0., max(score["controls"][k]["false_acceptance"] for k in ("256qam", "4fsk")) - .10)
                objective = (score["passed"], coverage.mean() + .30 * coverage.min() - 2 * excess,
                             score["high_snr_accuracy"])
                candidates.append(dict(timing=timing, constellation=constellation, max_leaf_nodes=leaves,
                                       seconds=perf_counter() - started,
                                       thresholds=thresholds, metrics=score))
                print(f"timing={timing} constellation={constellation} leaves={leaves} "
                      f"high-SNR accuracy={score['high_snr_accuracy']:.3f} "
                      f"coverage={score['high_snr_coverage']:.3f} control acceptance={score['control_false_acceptance']:.3f}", flush=True)
                if current_best is None or objective > current_best[0]:
                    current_best = objective, model, thresholds, width, timing, constellation

        objective, model, thresholds, width, timing, constellation = current_best
        # Persist the selected estimator before opening the held-out predictions.
        model_path = output / "model.joblib"
        artifact = dict(profile=PROFILE, model=model, thresholds=thresholds, timing=timing,
                        constellation=constellation, matched_symbols=matched_symbols, feature_width=width,
                        labels=LABELS, sklearn_version=version("scikit-learn"), qualified=False,
                        manifest_sha256=hashlib.sha256((output / "manifest.jsonl").read_bytes()).hexdigest())
        joblib.dump(artifact, model_path, compress=3)
        loaded = joblib.load(model_path)
        label, confidence, accepted = decisions(loaded["model"], features[test, :width], thresholds)
    score = evaluate(test_rows, label, confidence, accepted, adjacent_gate=retry, positive_snr=positive_snr)
    with (output / "test_predictions.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        for row, predicted, prob, accept in zip(test_rows, label, confidence, accepted):
            stream.write(json.dumps(dict(index=row["index"], predicted=str(predicted), confidence=float(prob),
                                         accepted=bool(accept))) + "\n")
    artifact["qualified"] = bool(objective[0] and score["passed"])
    joblib.dump(artifact, model_path, compress=3)
    result = dict(profile=PROFILE, seed=seed, model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
                  manifest_sha256=artifact["manifest_sha256"], qualified=artifact["qualified"],
                  selected=dict(timing=timing, constellation=constellation, matched_symbols=matched_symbols,
                  max_leaf_nodes=model.max_leaf_nodes, thresholds=thresholds), candidates=candidates, test=score,
                  split_windows={name: int((split == name).sum()) for name in ("train", "validation", "test")},
                  versions={name: version(name) for name in ("numpy", "scipy", "scikit-learn", "torchsig")})
    write_json(output / "metrics.json", result)
    print(json.dumps(score, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--parents", type=int, default=124, help="Training parents per known modulation")
    parser.add_argument("--controls", type=int, default=32, help="Parents per challenge family and split")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--feature-workers", type=int, default=1, help="Processes for independent feature windows")
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--retry", action="store_true", help="Expose training to additional adjacent modulations")
    parser.add_argument("--positive-snr", action="store_true", help="Train and qualify in explicit bins above 0 dB")
    parser.add_argument("--matched-symbols", action="store_true", help="Include noise-corrected matched symbol statistics")
    parser.add_argument("--test-only", action="store_true", help="Generate independent test features and a manifest without fitting")
    args = parser.parse_args()
    if args.parents < 24 or min(args.controls, args.jobs, args.feature_workers) < 1 or not 0 <= args.seed < 2**32:
        parser.error("Require at least 24 training parents per class, positive controls/jobs and a 32-bit seed")
    args.output.mkdir(parents=True, exist_ok=False)
    rows, features, width = generate(args.output, args.parents, args.controls, args.seed, args.retry,
                                     positive_snr=args.positive_snr, matched_symbols=args.matched_symbols,
                                     feature_workers=args.feature_workers, test_only=args.test_only,
                                     keep_iq=not args.test_only)
    if args.test_only:
        return
    fit(args.output, rows, features, width, args.seed, args.jobs, args.retry,
        positive_snr=args.positive_snr, matched_symbols=args.matched_symbols)


if __name__ == "__main__":
    main()
