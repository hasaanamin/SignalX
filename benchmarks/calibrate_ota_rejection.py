"""Calibrate short-frame rejection against measured out-of-catalog signals."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from benchmarks.train_ota_scale import read_pool
from benchmarks.train_ota_short_neural import CLASSES, KNOWN

CATALOG = KNOWN.numpy()
OUTSIDE = np.setdiff1d(np.arange(len(CLASSES)), CATALOG)
NAMES = tuple(name.lower() for name in CLASSES)


def scores_for(estimator, data, batch, device):
    iq, labels, snr = data
    model = torch.jit.load(estimator, map_location=device).eval()
    with torch.inference_mode():
        probabilities = np.concatenate([model(row.to(device)).softmax(1).cpu().numpy() for row in iq.split(batch)])
    winner = probabilities.argmax(1)
    confidence = probabilities[np.arange(len(winner)), winner]
    margin = confidence - probabilities[:, OUTSIDE].max(1)
    return winner, confidence, margin, labels.numpy(), snr.numpy()


def evaluate(data, thresholds, margins):
    winner, confidence, gap, labels, snr = data
    cutoffs = np.array([thresholds.get(label, np.inf) for label in NAMES])
    minimum_gaps = np.array([margins.get(label, -np.inf) for label in NAMES])
    accepted = (confidence >= cutoffs[winner]) & (gap >= minimum_gaps[winner])
    known = np.isin(labels, CATALOG)
    output = {}
    for name, scope in [(str(level), snr == level) for level in (-6, -4, -2, 0, 2, 4)] + [("at_or_above_0", snr >= 0)]:
        eligible = known & scope
        outside = ~known & scope
        wins = int((eligible & accepted & (winner == labels)).sum())
        invalid = int((outside & accepted).sum())
        output[name] = dict(correct=wins, known=int(eligible.sum()), outside=int(outside.sum()),
                            false_accepts=invalid, accuracy=wins / int(eligible.sum()),
                            false_acceptance=invalid / int(outside.sum()))
    return output


def class_options(data, target, previous_cutoff, budget):
    winner, confidence, gap, labels, snr = data
    chosen = (winner == target) & (snr >= -6)
    correct = labels[chosen] == target
    outside = ~np.isin(labels[chosen], CATALOG)
    level = snr[chosen]
    false_control = outside & (level == 0)
    reward = np.select([level == 0, level < 0], [1., .12], default=.055)
    reward = np.where(correct, reward, np.where(outside, -.14 * reward, -.08 * reward))
    cutoffs = np.unique(np.r_[np.arange(.30, .96, .025), previous_cutoff, 1.])
    gaps = (0., .02, .04, .06, .08, .10, .15, .20, .25, .30, .35, .40, .50)
    options = {}
    for cutoff in cutoffs:
        confidence_passes = confidence[chosen] >= cutoff
        for minimum_gap in gaps:
            accepted = confidence_passes & (gap[chosen] >= minimum_gap)
            cost = int((accepted & false_control).sum())
            if cost > budget:
                continue
            value = (float(reward[accepted].sum()), float(cutoff), minimum_gap)
            if cost not in options or value > options[cost]:
                options[cost] = value
    return options


def calibrate(data, baseline, max_false_rate):
    outside_zero = (~np.isin(data[3], CATALOG) & (data[4] == 0)).sum()
    budget = int(outside_zero * max_false_rate)
    states = {0: (0., [])}
    for target in CATALOG:
        label = NAMES[target]
        options = class_options(data, target, baseline.get(label, .5), budget)
        selected = {}
        for used, (score, path) in states.items():
            for price, (reward, cutoff, gap) in options.items():
                cost = used + price
                if cost <= budget and (cost not in selected or score + reward > selected[cost][0]):
                    selected[cost] = (score + reward, [*path, (label, cutoff, gap)])
        states = selected
    _, path = max(states.values(), key=lambda item: item[0])
    return ({label: cutoff for label, cutoff, _ in path}, {label: gap for label, _, gap in path})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "network", "validation", "test", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--false-rate", type=float, default=.035)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.false_rate <= 1 or args.batch < 1:
        parser.error("Use a positive batch size and a false acceptance fraction between zero and one")
    torch.set_num_threads(2)
    device = torch.device("cuda" if args.cuda else "cpu")
    args.output.mkdir(exist_ok=True, parents=True)
    artifact = joblib.load(args.base)
    entry = artifact["models"][128]
    if entry["model"].network != args.network.read_bytes() or tuple(entry["model"].classes_) != NAMES:
        raise ValueError("The network must be the short estimator embedded in the base checkpoint")
    baseline = entry["thresholds"]
    original_margins = entry.get("outside_margin", {})
    with threadpool_limits(2):
        print("Scoring publisher validation frames", flush=True)
        validation = scores_for(str(args.network), read_pool(args.validation), args.batch, device)
        thresholds, margins = calibrate(validation, baseline, args.false_rate)
        print("Scoring frozen publisher test frames", flush=True)
        test = scores_for(str(args.network), read_pool(args.test), args.batch, device)
    report = dict(false_acceptance_limit_on_validation=args.false_rate, thresholds=thresholds, margins=margins,
                  validation=dict(baseline=evaluate(validation, baseline, original_margins),
                                  candidate=evaluate(validation, thresholds, margins)),
                  test=dict(baseline=evaluate(test, baseline, original_margins),
                            candidate=evaluate(test, thresholds, margins)))
    entry["thresholds"] = thresholds
    entry["outside_margin"] = margins
    path = args.output / "model.joblib"
    joblib.dump(artifact, path, compress=3)
    report["model_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Exact 0 dB", {label: summary["0"] for label, summary in report["test"].items()}, flush=True)


if __name__ == "__main__":
    main()
