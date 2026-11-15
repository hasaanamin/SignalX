"""Qualify the six supported demodulator routes on fresh independent parents."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.train_waveform_classifier import POSITIVE_SNRS, _extract_windows, decisions, evaluate, generate
from generate_torchsig_detector_dataset import write_json
from signal_processing.classification.waveform_features import LABELS, WINDOW

ROUTES = tuple(label for label in LABELS if label != "64qam")


def qualifying(metrics):
    return (metrics["control_false_acceptance"] <= .05 and metrics["adjacent_passed"]
            and all(metrics["high_snr_by_class"][label]["precision"] >= .95
                    and metrics["high_snr_by_class"][label]["coverage"] >= .70 for label in ROUTES)
            and metrics["high_snr_by_class"]["64qam"]["coverage"] <= .05)


def qualify(model_path, output, seed):
    trained = json.loads(model_path.with_name("metrics.json").read_text())
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if model_hash != trained["model_sha256"]:
        raise ValueError("Model identity does not match training report")
    artifact = joblib.load(model_path)
    selected = trained["selected"]
    validation = next(c["metrics"] for c in trained["candidates"] if
                      (c["timing"], c["constellation"], c["max_leaf_nodes"])
                      == (selected["timing"], selected["constellation"], selected["max_leaf_nodes"]))
    if set(artifact["thresholds"]) != set(ROUTES) or not qualifying(validation):
        raise ValueError("The validation result did not establish the intended six-route scope")
    rows, features, _ = generate(output, 124, 40, seed, retry=True, test_only=True)
    with threadpool_limits(limits=2):
        labels, confidence, accepted = decisions(artifact["model"], features[:, :artifact["feature_width"]],
                                                  artifact["thresholds"])
    test = evaluate(rows, labels, confidence, accepted, adjacent_gate=True)
    passed = bool(qualifying(test))
    report = dict(seed=seed, selected_routes=ROUTES, passed=passed, original_model_sha256=model_hash,
                  evaluation_manifest_sha256=hashlib.sha256((output / "manifest.jsonl").read_bytes()).hexdigest(),
                  validation=validation, test=test)
    with (output / "predictions.jsonl").open("x", encoding="utf8") as records:
        for row, prediction, score, routed in zip(rows, labels, confidence, accepted):
            records.write(json.dumps(dict(index=row["index"], prediction=str(prediction),
                                         score=float(score), accepted=bool(routed))) + "\n")
    if passed:
        artifact["qualified_labels"] = ROUTES
        artifact["route_qualification"] = report["evaluation_manifest_sha256"]
        checkpoint = output / "model.joblib"
        joblib.dump(artifact, checkpoint, compress=3)
        report["qualified_model_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    write_json(output / "metrics.json", report)
    print(json.dumps(dict(passed=passed, control_false_acceptance=test["control_false_acceptance"],
                          high_snr_by_class=test["high_snr_by_class"]), indent=2), flush=True)
    return passed


def positive_report(rows, predictions, accepted, scope):
    truth = np.array([row["label"] for row in rows])
    snr = np.array([np.nan if row["snr_db"] is None else row["snr_db"] for row in rows])
    eligible = np.isin(truth, scope)
    positive = snr > 0
    accepted = accepted & np.isin(predictions, scope)
    correct = accepted & (truth == predictions)
    per_label = {}
    for label in scope:
        cohorts = {}
        for level in (value for value in POSITIVE_SNRS if value > 0):
            actual = (snr == level) & (truth == label)
            routed = (snr == level) & accepted & (predictions == label)
            cohorts[str(level)] = dict(windows=int(actual.sum()), correct=int((actual & correct).sum()),
                                       routed=int(routed.sum()))
        routed = accepted & (predictions == label) & (positive | ~eligible)
        total = int(routed.sum())
        precision = float(correct[routed].mean()) if total else 0.
        per_label[label] = dict(precision=precision, cohorts=cohorts, passed=precision >= .95 and all(
            item["windows"] > 0 and item["correct"] >= .70 * item["windows"]
            and item["correct"] >= .95 * item["routed"] for item in cohorts.values()))
    controls = {}
    for label in sorted(set(truth[~eligible])):
        mask = truth == label
        if label in LABELS:
            mask &= positive
        controls[str(label)] = float(accepted[mask].mean())
    challenge = ~eligible & (positive | ~np.isin(truth, LABELS))
    false_route = float(accepted[challenge].mean())
    deployment = eligible & positive
    correctly_routed = int((correct & deployment).sum())
    windows = int(deployment.sum())
    return dict(by_label=per_label, false_route_rate=false_route, controls=controls,
                windows=windows, correctly_routed=correctly_routed,
                passed=bool(scope and false_route <= .05
                            and all(controls.get(label, 0.) <= .10 for label in ("256qam", "4fsk"))
                            and all(controls.get(label, 0.) <= .05 for label in LABELS if label not in scope)
                            and all(result["passed"] for result in per_label.values())))


def calibrate_positive(rows, data, artifact):
    """Set confidence cutoffs on validation parents, including near-zero cohorts."""
    labels, confidence, _ = decisions(artifact["model"], data, {})
    truth = np.array([row["label"] for row in rows])
    snr = np.array([np.nan if row["snr_db"] is None else row["snr_db"] for row in rows])
    levels = np.asarray([level for level in POSITIVE_SNRS if level > 0])
    regions = snr == levels[:, None]
    relevant = (snr > 0) | ~np.isin(truth, LABELS)
    thresholds, minimum_snr = {}, {}
    for label in LABELS:
        winning = labels == label
        correct = truth[winning] == label
        scores = confidence[winning]
        expected = (regions & (truth == label)).sum(axis=1)
        cohort = regions[:, winning]
        for floor in ((-np.inf, 5., 5.5, 6., 6.5, 7.) if label == "16qam" else (-np.inf,)):
            band_ok = data[winning, 0] >= floor
            for cutoff in np.unique(scores[band_ok]):
                accepted = band_ok & (scores >= cutoff)
                accepted_by_snr = cohort & accepted
                hits = (accepted_by_snr & correct).sum(axis=1)
                tested = accepted & relevant[winning]
                if (tested.any() and correct[tested].mean() >= .965
                        and np.all(hits >= .95 * accepted_by_snr.sum(axis=1))
                        and np.all(hits >= .70 * expected)):
                    thresholds[label] = float(cutoff)
                    if np.isfinite(floor):
                        minimum_snr[label] = floor
                    break
            if label in thresholds:
                break
    return thresholds, minimum_snr


def _recorded_features(indices, *, path, artifact_options):
    recorded = np.memmap(path, dtype="<c8", mode="r").reshape(-1, WINDOW)
    return _extract_windows(recorded[indices], *artifact_options)


def read_fresh_holdout(root, artifact, workers, excluded_rows):
    manifest = (root / "manifest.jsonl").read_bytes()
    rows = [row for line in manifest.splitlines() if (row := json.loads(line))["split"] == "test"]
    for field in ("seed", "parent_sha256"):
        prior = {row[field] for row in excluded_rows if row[field] is not None}
        if any(row[field] in prior for row in rows):
            raise ValueError(f"Holdout shares a {field} with classifier development")
    indices = np.asarray([row["index"] for row in rows])
    artifact_options = (artifact.get("constellation", False), artifact.get("matched_symbols", False))
    digest = hashlib.sha256(manifest).hexdigest()
    with np.load(root / "features.npz") as stored:
        if ("matched_symbols" in stored and
                (bool(stored["constellation"]), bool(stored["matched_symbols"])) == artifact_options):
            return rows, stored["features"][indices], digest
    blocks = np.array_split(indices, (len(indices) + 31) // 32)
    extract = partial(_recorded_features, path=root / "iq.cf32",
                      artifact_options=artifact_options)
    with ProcessPoolExecutor(workers) as pool:
        features = np.concatenate(list(pool.map(extract, blocks)))
    return rows, features, digest


def qualify_positive(model_path, output, baseline, *, holdout=None, feature_workers=1, requested_scope=None):
    """Freeze the route list on development data and verify the exact list on the holdout."""
    root = model_path.parent
    manifest = (root / "manifest.jsonl").read_bytes()
    digest = hashlib.sha256(manifest).hexdigest()
    model_bytes = model_path.read_bytes()
    model_hash = hashlib.sha256(model_bytes).hexdigest()
    training = json.loads((root / "metrics.json").read_text())
    artifact = joblib.load(model_path)
    if (model_hash != training["model_sha256"] or artifact["manifest_sha256"] != digest
            or not training["test"]["positive_snr"]):
        raise ValueError("Expected a verified positive-SNR training trial")
    rows = [json.loads(line) for line in manifest.splitlines()]
    with np.load(root / "features.npz") as data:
        features = data["features"]

    def evaluate_partition(model, subset, values, scope):
        values = values[:, :model["feature_width"]]
        with threadpool_limits(limits=2):
            labels, _, accepted = decisions(model["model"], values, model["thresholds"])
        floor = model.get("minimum_inband_snr", {})
        accepted &= values[:, 0] >= np.asarray([floor.get(label, -np.inf) for label in labels])
        return positive_report(subset, labels, accepted, scope)

    validation_rows = [row for row in rows if row["split"] == "validation"]
    validation_features = features[[row["index"] for row in validation_rows]]
    if holdout is not None:
        with threadpool_limits(limits=2):
            thresholds, floor = calibrate_positive(validation_rows, validation_features, artifact)
        artifact["thresholds"], artifact["minimum_inband_snr"] = thresholds, floor
    screen = evaluate_partition(artifact, validation_rows, validation_features, LABELS)
    scope = tuple(label for label in LABELS if screen["by_label"][label]["passed"])
    if requested_scope is not None:
        if not set(requested_scope) <= set(scope):
            raise ValueError("Every requested route must pass validation")
        scope = tuple(label for label in scope if label in requested_scope)
    validation = evaluate_partition(artifact, validation_rows, validation_features, scope)
    if holdout is None:
        test_rows = [row for row in rows if row["split"] == "test"]
        test_features, test_digest = features[[row["index"] for row in test_rows]], digest
    else:
        print(f"Development routes {scope}, now measuring the fresh holdout", flush=True)
        test_rows, test_features, test_digest = read_fresh_holdout(holdout, artifact, feature_workers, rows)
    test = evaluate_partition(artifact, test_rows, test_features, scope)
    passed = validation["passed"] and test["passed"]
    report = dict(original_model_sha256=model_hash, manifest_sha256=digest, scope=scope, passed=passed,
                  test_manifest_sha256=test_digest, thresholds=artifact["thresholds"],
                  minimum_inband_snr=artifact.get("minimum_inband_snr", {}),
                  validation_screen=screen, validation=validation, test=test)
    if baseline is not None:
        original = joblib.load(baseline)
        original_scope = LABELS if original["qualified"] else original["qualified_labels"]
        report["baseline_test"] = evaluate_partition(original, test_rows, test_features, original_scope)
    if passed:
        artifact["qualified"] = scope == LABELS
        artifact["qualified_labels"] = scope
        artifact["route_qualification"] = test_digest
        checkpoint = output / "model.joblib"
        joblib.dump(artifact, checkpoint, compress=3)
        report["qualified_model_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    write_json(output / "metrics.json", report)
    print(dict(scope=scope, validation=validation["passed"], test=test["passed"],
               correct=test["correctly_routed"], windows=test["windows"], false_route=test["false_route_rate"]),
          flush=True)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", default=20261122, type=int)
    parser.add_argument("--positive-snr", action="store_true", help="Use the trial's fixed positive-SNR holdout")
    parser.add_argument("--baseline", type=Path, help="Compare an existing checkpoint on the same holdout")
    parser.add_argument("--fresh-holdout", type=Path, help="Recalibrate and validate on a different trial's test IQ")
    parser.add_argument("--scope", nargs="+", choices=LABELS, help="Limit qualification to a fixed list of routes")
    parser.add_argument("--feature-workers", type=int, default=1)
    args = parser.parse_args()
    if args.feature_workers < 1:
        parser.error("Use at least one feature worker")
    args.output.mkdir(parents=True, exist_ok=False)
    if args.positive_snr:
        return int(not qualify_positive(args.model, args.output, args.baseline,
                                        holdout=args.fresh_holdout, feature_workers=args.feature_workers,
                                        requested_scope=args.scope))
    return int(not qualify(args.model, args.output, args.seed))


if __name__ == "__main__":
    raise SystemExit(main())
