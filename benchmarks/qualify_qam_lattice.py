"""Calibrate a two-half 64-QAM lattice check against recorded control classes."""

import argparse
import json
from math import log, nextafter
from pathlib import Path

import joblib

from signal_processing.classification.ota_features import COHERENT_SAMPLES
from signal_processing.classification.qam_likelihood import QAMEvidence, match_qam_order


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("evidence", "base", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.evidence.read_text(encoding="utf-8"))
    cases = result["by_recording"]
    # The retained order must win by a likelihood ratio of at least 100 on
    # each half. Normalize using the least supported number of real symbols.
    gates = {"64qam": dict(margin=log(100) / (.035 * COHERENT_SAMPLES - 20),
                           variance=.5 / (1 + .90**2 * 21), clock=.035,
                           carrier_min=.035, carrier_max=.18)}
    false_moments = []
    for case in cases:
        if case["split"] not in ("train", "validation") or case["expected"] == "64qam":
            continue
        for row in case["evidence"]:
            if row and match_qam_order(QAMEvidence(**row), gates):
                false_moments.append(row["fourth_moment"])
    if false_moments:
        gates["64qam"]["fourth_min"] = nextafter(max(false_moments), float("inf"))
    records = []
    for case in cases:
        hits = sum(bool(row and match_qam_order(QAMEvidence(**row), gates)) for row in case["evidence"])
        observation = {"name": case["capture"], "expected": case["expected"], "split": case["split"],
                       "accepted_as_64qam": hits, "windows": len(case["evidence"])}
        records.append(observation)
        if hits or case["expected"] == "64qam":
            print(observation, flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = joblib.load(args.base)
    checkpoint.setdefault("qam_likelihood", {}).update(gates)
    checkpoint["qam_confirmed_orders"] = ("64qam",)
    joblib.dump(checkpoint, args.output / "model.joblib", compress=3)
    (args.output / "metrics.json").write_text(json.dumps(dict(gates=gates, captures=records), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
