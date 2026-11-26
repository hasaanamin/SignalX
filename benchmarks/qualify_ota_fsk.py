"""Train and qualify a two-tone FSK verifier on acquired OTA signals."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits

from benchmarks.evaluate_ota_modulation import capture_cases, capture_partition
from benchmarks.replay_ota_scale import sjsu_cases
from benchmarks.train_ota_capture_verifier import migou_cases
from signal_processing.classification.fsk_features import (
    FSK_SAMPLES,
    FSK_SHORT_SAMPLES,
    two_tone_features,
)

MODEMS = {
    "fldigi": "train", "mixw": "train", "multipsk": "train", "true_tty": "validation", "winwarbler": "test",
}


def rtty_archive(path, size):
    with ZipFile(path) as archive:
        with archive.open("labels.csv") as labels:
            rows = list(csv.DictReader(io.TextIOWrapper(labels, encoding="utf-8")))
        with archive.open("data_iq.npy") as data:
            iq = np.load(data, allow_pickle=False)
    if (iq.shape != (len(rows), FSK_SAMPLES) or not np.iscomplexobj(iq)
            or [int(row["Idx"]) for row in rows] != list(range(len(iq)))):
        raise ValueError("The source IQ and label indices do not match")
    parts = [two_tone_features(batch[:, :size]) for batch in np.array_split(iq, (len(iq) + 127) // 128)]
    return np.concatenate(parts), np.array([row["Label"] for row in rows]), np.array([int(row["SNR"]) for row in rows])


def recording_features(case, count, size):
    begin, end = case["start"], case["stop"]
    available = (end - begin) // size
    positions = begin + size * np.linspace(0, available - 1, min(count, available), dtype=int)
    iq = np.stack([case["iq"][position:position + size] for position in positions])
    return two_tone_features(iq)


def controls(data, prior, migou, size):
    raw = [*capture_cases(data, prior), *sjsu_cases(data)]
    split = {"train": [], "validation": [], "test": []}
    for case in raw:
        split[capture_partition(case)].append((case["capture"], recording_features(case, 96, size)))
    for case in migou_cases(migou):
        # CPFSK and GFSK can use two tone states, so they are ambiguous controls.
        if case["expected"] not in ("cpfsk", "gfsk"):
            split[capture_partition(case)].append((case["capture"], recording_features(case, 96, size)))
    return split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--migou", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=FSK_SAMPLES, choices=(FSK_SHORT_SAMPLES, FSK_SAMPLES))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    features, modems, levels = rtty_archive(args.archive, args.samples)
    groups = np.array([MODEMS[modem] for modem in modems])
    with threadpool_limits(1):
        other = controls(args.data, args.prior, args.migou, args.samples)
        train = groups == "train"
        nonfsk_train = np.concatenate([x for _, x in other["train"]])
        selected = np.ones(int(train.sum()), dtype=np.int8)
        model = ExtraTreesClassifier(n_estimators=132, min_samples_leaf=5, max_features=.7,
                                     class_weight="balanced", random_state=2390, n_jobs=3)
        model.fit(np.concatenate((features[train], nonfsk_train)),
                  np.r_[selected, np.zeros(len(nonfsk_train), dtype=np.int8)])
        model.n_jobs = 1
        validation = [(name, model.predict_proba(x)[:, 1]) for name, x in other["validation"]]
        cutoff = next((float(value) for value in np.linspace(.5, 1., 501)
                       if all((p >= value).mean() <= .02 for _, p in validation)), None)
        if cutoff is None:
            raise ValueError("No threshold controls held-out false accepts")
        score = model.predict_proba(features)[:, 1]
        report = {"archive_sha256": None, "test_modem": "winwarbler", "train_frames": int(train.sum()),
                  "train_control_frames": len(nonfsk_train), "cutoff": cutoff,
                  "observation_samples": args.samples, "by_level": {}, "negative_controls": {}}
        for split in ("validation", "test"):
            report["by_level"][split] = {}
            for snr in np.unique(levels):
                values = score[(groups == split) & (levels == snr)]
                if len(values):
                    report["by_level"][split][str(snr)] = dict(windows=len(values), correct=int((values >= cutoff).sum()))
        for name, x in (*other["validation"], *other["test"]):
            accepted = model.predict_proba(x)[:, 1] >= cutoff
            report["negative_controls"][name] = dict(windows=len(x), false_accepts=int(accepted.sum()))
    with args.archive.open("rb") as f:
        report["archive_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    print("Recorded 2-FSK windows by modem", Counter(modems), flush=True)
    print("Validation-selected cutoff", cutoff, "held-out by SNR", report["by_level"]["test"], flush=True)
    print("Negative controls", report["negative_controls"], flush=True)
    joblib.dump(dict(model=model, cutoff=cutoff, samples=args.samples), args.output / "fsk_verifier.joblib", compress=3)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
